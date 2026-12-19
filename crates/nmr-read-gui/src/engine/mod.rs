use crate::nodes::{NmrNode, NodeOutput};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Signal1D, Signal2D};
use nmr_workflow::{
    InPinId as WfInPinId, NodeId as WfNodeId, NodePos, OutPinId as WfOutPinId, Wire, WorkflowGraph,
    WorkflowNode,
};
use std::collections::{BTreeMap, HashMap};

pub use nmr_workflow::register_loaded_dataset;

/// Cross-platform elapsed timer compatible with both native and `wasm32-unknown-unknown`.
#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
}

/// Evaluation results for the entire node graph, keyed by `egui_snarl::NodeId`.
#[derive(Default)]
pub struct EvalResults {
    pub outputs: HashMap<NodeId, NodeOutput>,
    pub timings_ms: HashMap<NodeId, f64>,
    pub errors: HashMap<NodeId, String>,
    pub total_ms: f64,
}

/// Convert an `egui_snarl::Snarl<NmrNode>` into a headless `WorkflowGraph`,
/// preserving exact `NodeId`s, canvas positions (`pos`), `open` state, and wires.
pub fn snarl_to_workflow_graph(snarl: &Snarl<NmrNode>) -> WorkflowGraph {
    let mut nodes = BTreeMap::new();
    for (id, value) in snarl.node_ids() {
        let (pos, open) = snarl
            .get_node_info(id)
            .map(|info| (NodePos::new(info.pos.x, info.pos.y), info.open))
            .unwrap_or((NodePos::default(), true));
        nodes.insert(
            WfNodeId(id.0),
            WorkflowNode {
                value: value.clone(),
                pos,
                open,
            },
        );
    }
    let wires = snarl
        .wires()
        .map(|(out_pin, in_pin)| Wire {
            out_pin: WfOutPinId {
                node: WfNodeId(out_pin.node.0),
                output: out_pin.output,
            },
            in_pin: WfInPinId {
                node: WfNodeId(in_pin.node.0),
                input: in_pin.input,
            },
        })
        .collect();
    WorkflowGraph { nodes, wires }
}

/// Convert a headless `WorkflowGraph` into an `egui_snarl::Snarl<NmrNode>`,
/// preserving exact sparse `Slab` node IDs, `pos`, `open`, and wires.
pub fn workflow_graph_to_snarl(graph: &WorkflowGraph) -> serde_json::Result<Snarl<NmrNode>> {
    let val = serde_json::to_value(graph)?;
    serde_json::from_value(val)
}

/// Evaluate all nodes in `snarl` by delegating to `nmr_workflow::evaluate_graph_with_clock`.
pub fn evaluate_graph(
    snarl: &Snarl<NmrNode>,
    datasets_1d: &BTreeMap<String, Signal1D>,
    datasets_2d: &BTreeMap<String, Signal2D>,
) -> EvalResults {
    let graph = snarl_to_workflow_graph(snarl);
    let wf = nmr_workflow::evaluate_graph_with_clock(&graph, datasets_1d, datasets_2d, now_ms);
    EvalResults {
        outputs: wf
            .outputs
            .into_iter()
            .map(|(id, v)| (NodeId(id.0), v))
            .collect(),
        timings_ms: wf
            .timings_ms
            .into_iter()
            .map(|(id, v)| (NodeId(id.0), v))
            .collect(),
        errors: wf
            .errors
            .into_iter()
            .map(|(id, v)| (NodeId(id.0), v))
            .collect(),
        total_ms: wf.total_ms,
    }
}
