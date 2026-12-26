use crate::graph::{NodeId, Wire, WorkflowNode};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Incoming wire lookup: `(target_node, input_idx) -> source_node`.
pub(super) type IncomingWires = HashMap<(NodeId, usize), NodeId>;

/// Output of Kahn topological sorting, including unresolved cycle/blocked diagnostics.
pub(super) struct TopoOrder {
    pub order: Vec<NodeId>,
    pub cycle_errors: HashMap<NodeId, String>,
}

/// Build the `(target_node, input_idx) -> source_node` wire lookup table.
pub(super) fn build_incoming_wires(wires: &[Wire]) -> IncomingWires {
    let mut incoming = HashMap::new();
    for wire in wires {
        incoming.insert((wire.in_pin.node, wire.in_pin.input), wire.out_pin.node);
    }
    incoming
}

/// Compute a deterministic iterative Kahn topological order for all nodes in `nodes`.
///
/// Nodes in a cycle or downstream of a cycle are omitted from `order` and reported in
/// `cycle_errors`.
pub(super) fn topological_sort(
    nodes: &BTreeMap<NodeId, WorkflowNode>,
    incoming: &IncomingWires,
) -> TopoOrder {
    let all_ids: Vec<NodeId> = nodes.keys().copied().collect();
    let known: HashSet<NodeId> = all_ids.iter().copied().collect();

    let mut preds: HashMap<NodeId, HashSet<NodeId>> = HashMap::new();
    let mut succs: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (&(dst, _input), &src) in incoming {
        if known.contains(&src) && known.contains(&dst) && preds.entry(dst).or_default().insert(src)
        {
            succs.entry(src).or_default().push(dst);
        }
    }

    let mut indegree: HashMap<NodeId, usize> = all_ids
        .iter()
        .map(|id| (*id, preds.get(id).map_or(0, HashSet::len)))
        .collect();

    // Iterative Kahn topological sort (deterministic: seed in ascending NodeId order).
    let mut queue: VecDeque<NodeId> = all_ids
        .iter()
        .copied()
        .filter(|id| indegree[id] == 0)
        .collect();
    let mut order: Vec<NodeId> = Vec::with_capacity(all_ids.len());
    while let Some(id) = queue.pop_front() {
        order.push(id);
        if let Some(next_nodes) = succs.get(&id) {
            for &dst in next_nodes {
                let deg = indegree.get_mut(&dst).expect("known successor");
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(dst);
                }
            }
        }
    }

    let cycle_errors = if order.len() < all_ids.len() {
        build_cycle_errors(&all_ids, &preds, &indegree)
    } else {
        HashMap::new()
    };

    TopoOrder {
        order,
        cycle_errors,
    }
}

/// Whatever Kahn could not schedule is in a cycle or downstream of one.
/// Kahn alone cannot soundly pinpoint exact cycle members (that needs SCCs; a
/// sink-stripping pass falsely implicates acyclic nodes on a path between two
/// cycles), so every unresolved node gets the same short diagnostic naming one
/// unresolved predecessor.
fn build_cycle_errors(
    all_ids: &[NodeId],
    preds: &HashMap<NodeId, HashSet<NodeId>>,
    indegree: &HashMap<NodeId, usize>,
) -> HashMap<NodeId, String> {
    let mut errors = HashMap::new();
    for &id in all_ids.iter().filter(|id| indegree[*id] > 0) {
        let blocker = preds
            .get(&id)
            .and_then(|p| p.iter().filter(|p| indegree[*p] > 0).min_by_key(|p| p.0))
            .copied();
        let msg = match blocker {
            Some(b) => format!(
                "Cycle or blocked by cyclic input: node #{} depends on unresolved node #{}; remove or rewire a connection in the cycle",
                id.0, b.0
            ),
            None => format!(
                "Cycle or blocked by cyclic input: node #{} could not be evaluated; remove or rewire a connection in the cycle",
                id.0
            ),
        };
        errors.insert(id, msg);
    }
    errors
}
