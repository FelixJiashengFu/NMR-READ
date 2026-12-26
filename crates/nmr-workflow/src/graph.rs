use crate::analysis::AnalysisSettings;
use crate::nodes::NmrNode;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Node identifier matching `egui_snarl::NodeId`'s transparent `usize` serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub usize);

/// Optional 2D canvas coordinates preserved losslessly across Studio and CLI round-trips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NodePos {
    pub x: f32,
    pub y: f32,
}

impl NodePos {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

fn default_open() -> bool {
    true
}

/// Serializable node entry matching `egui_snarl::Node<NmrNode>`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkflowNode {
    pub value: NmrNode,
    #[serde(default)]
    pub pos: NodePos,
    #[serde(default = "default_open")]
    pub open: bool,
}

/// Output pin identifier matching `egui_snarl::OutPinId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OutPinId {
    pub node: NodeId,
    pub output: usize,
}

/// Input pin identifier matching `egui_snarl::InPinId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct InPinId {
    pub node: NodeId,
    pub input: usize,
}

/// Directed wire connection matching `egui_snarl`'s wire schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Wire {
    pub out_pin: OutPinId,
    pub in_pin: InPinId,
}

/// Reference to a loaded dataset source node in a workflow graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedSource {
    pub node_id: NodeId,
    pub dataset_key: String,
    pub is_2d: bool,
}

/// Headless node graph container compatible with `egui_snarl::Snarl<NmrNode>` JSON.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkflowGraph {
    pub nodes: BTreeMap<NodeId, WorkflowNode>,
    pub wires: Vec<Wire>,
}

impl WorkflowGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_node(&mut self, pos: NodePos, value: NmrNode) -> NodeId {
        let next = self.nodes.keys().next_back().map_or(0, |id| id.0 + 1);
        let id = NodeId(next);
        self.nodes.insert(
            id,
            WorkflowNode {
                value,
                pos,
                open: true,
            },
        );
        id
    }

    pub fn connect(&mut self, out_pin: OutPinId, in_pin: InPinId) {
        let wire = Wire { out_pin, in_pin };
        if !self.wires.contains(&wire) {
            self.wires.push(wire);
        }
    }

    pub fn disconnect(&mut self, out_pin: OutPinId, in_pin: InPinId) {
        self.wires
            .retain(|w| w.out_pin != out_pin || w.in_pin != in_pin);
    }

    pub fn get_node(&self, id: NodeId) -> Option<&NmrNode> {
        self.nodes.get(&id).map(|n| &n.value)
    }

    pub fn node_ids(&self) -> impl Iterator<Item = (NodeId, &NmrNode)> {
        self.nodes.iter().map(|(&id, node)| (id, &node.value))
    }

    pub fn wires(&self) -> impl Iterator<Item = (OutPinId, InPinId)> + '_ {
        self.wires.iter().map(|w| (w.out_pin, w.in_pin))
    }

    /// List all `LoadedDataset1D` and `LoadedDataset2D` source nodes in ascending `NodeId` order.
    pub fn loaded_sources(&self) -> Vec<LoadedSource> {
        self.nodes
            .iter()
            .filter_map(|(&node_id, node)| match &node.value {
                NmrNode::LoadedDataset1D { dataset_key } => Some(LoadedSource {
                    node_id,
                    dataset_key: dataset_key.clone(),
                    is_2d: false,
                }),
                NmrNode::LoadedDataset2D { dataset_key } => Some(LoadedSource {
                    node_id,
                    dataset_key: dataset_key.clone(),
                    is_2d: true,
                }),
                _ => None,
            })
            .collect()
    }
}

/// Full `.nmrflow.json` workflow document preserving top-level `nodes`, `wires`, and `analysis`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkflowDocument {
    pub nodes: BTreeMap<NodeId, WorkflowNode>,
    pub wires: Vec<Wire>,
    #[serde(default)]
    pub analysis: AnalysisSettings,
}

impl WorkflowDocument {
    pub fn from_graph(graph: WorkflowGraph, analysis: AnalysisSettings) -> Self {
        Self {
            nodes: graph.nodes,
            wires: graph.wires,
            analysis,
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }

    pub fn from_json_str(text: &str) -> serde_json::Result<Self> {
        serde_json::from_str(text)
    }

    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_graph(&self) -> WorkflowGraph {
        WorkflowGraph {
            nodes: self.nodes.clone(),
            wires: self.wires.clone(),
        }
    }

    pub fn loaded_sources(&self) -> Vec<LoadedSource> {
        self.nodes
            .iter()
            .filter_map(|(&node_id, node)| match &node.value {
                NmrNode::LoadedDataset1D { dataset_key } => Some(LoadedSource {
                    node_id,
                    dataset_key: dataset_key.clone(),
                    is_2d: false,
                }),
                NmrNode::LoadedDataset2D { dataset_key } => Some(LoadedSource {
                    node_id,
                    dataset_key: dataset_key.clone(),
                    is_2d: true,
                }),
                _ => None,
            })
            .collect()
    }
}
