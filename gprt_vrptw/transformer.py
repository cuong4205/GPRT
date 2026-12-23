from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import GPRTConfig
from .grammar import ARITY, Grammar, GrammarState, Tree, replace_subtree, subtree_at, tree_paths
from .improvement import EditSite, edit_features, site_options


@dataclass(slots=True)
class GeneratedExpression:
    tree: Tree
    token_ids: tuple[int, ...]
    log_probability: Tensor
    entropy: Tensor
    site: EditSite | None = None


class CausalTransformer(nn.Module):
    """Small decoder-only causal language model over prefix programs."""

    def __init__(self, grammar: Grammar, config: GPRTConfig):
        super().__init__()
        self.grammar = grammar
        self.config = config
        # BOS + max expression tokens + EOS.
        self.max_sequence_length = config.max_tokens + 2
        self.token_embedding = nn.Embedding(len(grammar.vocab), config.d_model, padding_idx=grammar.pad_id)
        self.position_embedding = nn.Embedding(self.max_sequence_length, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.layers = nn.TransformerEncoder(layer, config.num_layers, norm=nn.LayerNorm(config.d_model))
        self.output = nn.Linear(config.d_model, len(grammar.vocab))

    @staticmethod
    def causal_mask(length: int, device: torch.device | None = None) -> Tensor:
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, input_ids: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.max_sequence_length:
            raise ValueError("sequence exceeds learned positional embedding")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        if padding_mask is None:
            padding_mask = input_ids.eq(self.grammar.pad_id)
        encoded = self.layers(
            hidden,
            mask=self.causal_mask(input_ids.shape[1], input_ids.device),
            src_key_padding_mask=padding_mask,
        )
        return self.output(encoded)

    def edit_scores(self, op: str, tokens: list[list[int]]) -> Tensor:
        """One score per node in prefix order, before masking and normalization."""
        g = self.grammar
        width = max(map(len, tokens))
        ids = [[g.bos_id, *row] + [g.pad_id] * (width - len(row)) for row in tokens]
        # Reuse the scheduled operator's output column as a scalar score.
        # The final token sees the whole parent. Each node sees its causal prefix.
        return self(torch.tensor(ids, device=self.output.weight.device))[:, 1:, g.token_to_id[op]]

    def sample_edit(self, op: str, contexts: list[tuple[str, Tree]]) -> GeneratedExpression:
        """Choose a parent, a node within it, and one feature using the same decoder."""
        g = self.grammar
        options = site_options(contexts, g, op)
        parents = list(options)
        tokens = [g.encode_expression(t, False) for t in parents]
        scores = self.edit_scores(op, tokens)
        log_probs, entropies = [], []

        def draw(logits: Tensor) -> int:
            dist = torch.distributions.Categorical(logits=logits / self.config.temperature)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            return int(action.item())

        # Separate normalizations prevent long parents getting more mass by size.
        index = draw(torch.stack([scores[i, len(row) - 1] for i, row in enumerate(tokens)]))
        parent = parents[index]
        nodes = list(options[parent])
        position = nodes[draw(scores[index, nodes])]
        site = EditSite(parent, index + 1, options[parent][position])
        subtree = subtree_at(parent, site.path)
        # Insert the operator before the old subtree. Only the new right operand
        # is sampled here. Siblings after it are copied without policy gradients.
        prefix = [g.bos_id, *tokens[index][:position], g.token_to_id[op], *g.encode_expression(subtree, False)]
        features = edit_features(g, op, subtree)
        logits = self(torch.tensor([prefix], device=scores.device))[0, -1]
        feature = features[draw(logits[[g.token_to_id[x] for x in features]])]
        child = site.apply(op, feature)
        return GeneratedExpression(
            child, tuple(g.encode_expression(child, False)), torch.stack(log_probs).sum(),
            torch.stack(entropies).mean(), site,
        )

    def sample_replacement(self, parent: Tree, path: tuple[int, ...]) -> GeneratedExpression:
        """Draw one short subtree with the existing siblings fixed."""
        grammar = self.grammar
        at = tree_paths(parent).index(path)
        encoded = grammar.encode_expression(parent, include_special=False)
        prefix = encoded[:at]
        token_limit, _ = grammar.replacement_budget(parent, path)
        state = GrammarState([len(path)])
        tokens, log_probs, entropies = [], [], []
        device = self.output.weight.device
        while not state.complete:
            remaining = token_limit - len(tokens) - 1
            valid = [token for token in grammar.valid_tokens(state)
                     if len(state.pending_depths) - 1 + ARITY.get(token, 0) <= remaining]
            token_ids = [grammar.token_to_id[token] for token in valid]
            inputs = torch.tensor([[grammar.bos_id, *prefix, *tokens]], device=device)
            logits = self(inputs)[0, -1, token_ids] / self.config.temperature
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            chosen = int(action.item())
            log_probs.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            grammar.step(state, valid[chosen])
            tokens.append(token_ids[chosen])
        child = replace_subtree(parent, path, grammar.decode_expression(tokens))
        return GeneratedExpression(child, tuple(grammar.encode_expression(child, False)),
                                   torch.stack(log_probs).sum(), torch.stack(entropies).mean())

    def generate(
        self,
        count: int,
        *,
        temperature: float | None = None,
        greedy: bool = False,
        prefixes: list[tuple[int, ...]] | None = None,
    ) -> list[GeneratedExpression]:
        if count < 1:
            return []
        temperature = self.config.temperature if temperature is None else temperature
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if prefixes is not None and len(prefixes) != count:
            raise ValueError("Each sample needs one prefix (possibly empty)")
        device = next(self.parameters()).device
        sequences: list[list[int]] = [[self.grammar.bos_id] for _ in range(count)]
        expression_ids: list[list[int]] = [[] for _ in range(count)]
        states = [self.grammar.initial_state() for _ in range(count)]
        active = [True] * count
        log_probs: list[list[Tensor]] = [[] for _ in range(count)]
        entropies: list[list[Tensor]] = [[] for _ in range(count)]

        for position in range(self.config.max_tokens + 1):
            if not any(active):
                break
            ids = torch.tensor(sequences, dtype=torch.long, device=device)
            padding = ids.eq(self.grammar.pad_id)
            logits = self(ids, padding)[:, -1, :] / temperature
            for row in range(count):
                if not active[row]:
                    sequences[row].append(self.grammar.pad_id)
                    continue
                valid_ids = self.grammar.valid_token_ids(states[row])
                if prefixes is not None and position < len(prefixes[row]):
                    token_id = prefixes[row][position]
                    if token_id == self.grammar.eos_id or token_id not in valid_ids:
                        raise ValueError("Guided prefixes must contain valid expression tokens")
                    self.grammar.step(states[row], self.grammar.id_to_token[token_id])
                    if states[row].complete:
                        raise ValueError("Guided prefixes must leave a subtree to sample")
                    sequences[row].append(token_id)
                    expression_ids[row].append(token_id)
                    continue
                if (self.config.guided_mode == "additive_feature" and prefixes
                        and prefixes[row] and position == len(prefixes[row])):
                    # A constant only shifts every insertion score equally.
                    features = self.grammar.features
                    if self.config.advantage_mode == "parent_delta":
                        op, *parent = prefixes[row]
                        features = edit_features(
                            self.grammar, self.grammar.id_to_token[op],
                            self.grammar.decode_expression(parent),
                        )
                    valid_ids = [token_id for token_id in valid_ids
                                 if self.grammar.id_to_token[token_id] in features]
                    if not valid_ids:
                        raise ValueError("The guided correction needs a valid feature token")
                mask = torch.full_like(logits[row], float("-inf"))
                mask[valid_ids] = 0.0
                distribution = torch.distributions.Categorical(logits=logits[row] + mask)
                action = torch.argmax(distribution.logits) if greedy else distribution.sample()
                token_id = int(action.item())
                token = self.grammar.id_to_token[token_id]
                log_probs[row].append(distribution.log_prob(action))
                probabilities = distribution.probs
                safe_terms = torch.where(
                    probabilities > 0,
                    -probabilities * torch.log(probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny)),
                    torch.zeros_like(probabilities),
                )
                entropies[row].append(safe_terms.sum())
                sequences[row].append(token_id)
                if token == "EOS":
                    active[row] = False
                else:
                    self.grammar.step(states[row], token)
                    expression_ids[row].append(token_id)
        if any(active):
            raise RuntimeError("Grammar-constrained decoding failed to terminate")

        generated: list[GeneratedExpression] = []
        for row in range(count):
            tree = self.grammar.decode_expression(expression_ids[row])
            generated.append(
                GeneratedExpression(
                    tree=tree,
                    token_ids=tuple(expression_ids[row]),
                    log_probability=torch.stack(log_probs[row]).sum(),
                    entropy=torch.stack(entropies[row]).mean(),
                )
            )
        return generated

    def teacher_forced(
        self,
        trees: list[Tree],
        *,
        temperature: float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Score complete trees under the unconditional, grammar-masked policy."""
        if not trees:
            zero = self.output.weight.sum() * 0.0
            return zero.unsqueeze(0)[:0], zero, zero
        temperature = self.config.temperature if temperature is None else temperature
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        sequences = [self.grammar.encode_expression(tree) for tree in trees]
        max_len = max(len(sequence) for sequence in sequences)
        padded = [sequence + [self.grammar.pad_id] * (max_len - len(sequence)) for sequence in sequences]
        tensor = torch.tensor(padded, dtype=torch.long, device=next(self.parameters()).device)
        inputs, targets = tensor[:, :-1], tensor[:, 1:]
        logits = self(inputs, inputs.eq(self.grammar.pad_id)) / temperature
        grammar_mask = torch.full_like(logits, float("-inf"))
        for row, tree in enumerate(trees):
            state = self.grammar.initial_state()
            target_tokens = [self.grammar.id_to_token[int(value)] for value in targets[row] if int(value) != self.grammar.pad_id]
            for column, token in enumerate(target_tokens):
                valid_ids = self.grammar.valid_token_ids(state)
                grammar_mask[row, column, valid_ids] = 0.0
                if token != "EOS":
                    self.grammar.step(state, token)
            if len(target_tokens) < targets.shape[1]:
                grammar_mask[row, len(target_tokens) :, :] = 0.0
        logits = logits + grammar_mask
        log_distribution = torch.log_softmax(logits, dim=-1)
        target_mask = targets.ne(self.grammar.pad_id)
        selected = log_distribution.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        selected = selected * target_mask
        sequence_log_prob = selected.sum(dim=1)
        token_count = target_mask.sum().clamp_min(1)
        nll = -selected.sum() / token_count
        probabilities = log_distribution.exp()
        token_entropy = -(
            probabilities
            * torch.log(probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny))
        ).sum(dim=-1)
        entropy = (token_entropy * target_mask).sum() / token_count
        return sequence_log_prob, nll, entropy
