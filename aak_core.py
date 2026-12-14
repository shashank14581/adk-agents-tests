"""Offline implementation of the tested AAK algorithm subset.

Reference: shashank14581/agentic-ai-kit, commit e4d787ead45cf91e1c8850b59c82f997e862ad70
agentic_ai/memory/emotion/{tree_attention,rl,retrieval,config,topology}.py
MIT upstream; this is a reduced independent transcription, not the full package.
The benchmark can also import the native classes using --backend upstream.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class EventTreeNode:
    node_id: str
    node_type: str
    parent_id: str | None
    embedding: tuple | None
    provenance: str

class EventTree:
    def __init__(self, root):
        self.root_id = root.node_id
        self._nodes = {root.node_id: root}
    @property
    def nodes(self):
        return tuple(self._nodes.values())
    def add(self, node):
        if node.node_id in self._nodes or node.parent_id not in self._nodes:
            raise ValueError('Invalid tree node')
        self._nodes[node.node_id] = node
    def path_to_root(self, node_id):
        path = []
        while node_id is not None:
            path.append(node_id)
            node_id = self._nodes[node_id].parent_id
        return tuple(reversed(path))
    def depth(self, node_id):
        return len(self.path_to_root(node_id))-1

@dataclass(frozen=True)
class NodeAttention:
    node_id: str
    weight: float

@dataclass(frozen=True)
class AttentionResult:
    tree_embedding: tuple
    node_attention: tuple

class TreeAttentionEngine:
    """AAK default identity projections, zero depth and type biases."""
    def attend(self, query, tree):
        q = np.asarray(query, dtype=np.float64)
        nodes = [n for n in tree.nodes if n.embedding is not None]
        values = np.asarray([n.embedding for n in nodes], dtype=np.float64)
        logits = values @ q / np.sqrt(len(q))
        weights = np.exp(logits-logits.max()); weights /= weights.sum()
        return AttentionResult(tuple(weights @ values), tuple(NodeAttention(n.node_id, float(w)) for n,w in zip(nodes,weights)))

class LinearQLearner:
    """AAK linear Q update, restricted to one-step terminal episodes."""
    def __init__(self, input_dimension, number_of_actions, seed=42, learning_rate=.05, epsilon=.10):
        self.weights = np.zeros((number_of_actions,input_dimension), dtype=np.float64)
        self.bias = np.zeros(number_of_actions, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.lr = learning_rate; self.epsilon = epsilon
    def q_values(self,state):
        return self.weights @ np.asarray(state) + self.bias
    def select_action(self,state,explore=True):
        if explore and self.rng.random()<self.epsilon:
            return int(self.rng.integers(len(self.bias)))
        return int(np.argmax(self.q_values(state)))
    def update(self,state,action,environment_reward,next_state,terminal=True):
        if not terminal:
            raise ValueError('Offline subset only supports terminal episodes')
        x = np.asarray(state)
        error = environment_reward - (self.weights[action] @ x + self.bias[action])
        self.weights[action] += self.lr*error*x
        self.bias[action] += self.lr*error
