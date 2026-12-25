//! Compile-time bounds on `MultiStepper` union expansion.

use super::schema_compile::{AdditionalProps, CompiledSchema, SchemaId, SchemaNode};
use super::FsmError;

pub(crate) const MAX_BRANCHES: usize = 64;
pub(crate) const MAX_STEP_BUDGET: usize = MAX_BRANCHES * 4;

#[derive(Debug, Clone, Copy)]
struct Budget {
    branches: usize,
    steps: usize,
}

/// Reject schemas whose union expansion could exceed the bounded branch budget.
pub(crate) fn check_expansion_budget(schema: &CompiledSchema) -> Result<(), FsmError> {
    let mut memo = vec![None; schema.nodes.len()];
    let budget = node_budget(&schema.nodes, schema.root, &mut memo);
    if budget.branches > MAX_BRANCHES {
        return Err(FsmError::ExpansionBudget(format!(
            "union expansion requires {} branches (limit {MAX_BRANCHES})",
            budget.branches
        )));
    }
    if budget.steps > MAX_STEP_BUDGET {
        return Err(FsmError::ExpansionBudget(format!(
            "union expansion requires {} expansion steps (limit {MAX_STEP_BUDGET})",
            budget.steps
        )));
    }
    Ok(())
}

fn node_budget(nodes: &[SchemaNode], id: SchemaId, memo: &mut [Option<Budget>]) -> Budget {
    if let Some(Some(cached)) = memo.get(id) {
        return *cached;
    }
    let budget = match nodes.get(id) {
        Some(SchemaNode::Union(alts)) => {
            let mut branches = 0usize;
            let mut steps = 0usize;
            for &alt in alts {
                let child = node_budget(nodes, alt, memo);
                branches = branches.saturating_add(child.branches);
                steps = steps.saturating_add(child.steps);
            }
            Budget { branches, steps: steps.saturating_add(1) }
        }
        Some(SchemaNode::Array { items, .. }) => {
            let child = node_budget(nodes, *items, memo);
            Budget { branches: child.branches.max(1), steps: child.steps.max(1) }
        }
        Some(SchemaNode::Object { properties, additional, .. }) => {
            let mut branches = 1usize;
            let mut steps = 1usize;
            for prop in properties {
                let child = node_budget(nodes, prop.schema, memo);
                branches = branches.max(child.branches);
                steps = steps.max(child.steps);
            }
            if let AdditionalProps::Schema(sub) = additional {
                let child = node_budget(nodes, *sub, memo);
                branches = branches.max(child.branches);
                steps = steps.max(child.steps);
            }
            Budget { branches, steps }
        }
        _ => Budget { branches: 1, steps: 1 },
    };
    if let Some(slot) = memo.get_mut(id) {
        *slot = Some(budget);
    }
    budget
}
