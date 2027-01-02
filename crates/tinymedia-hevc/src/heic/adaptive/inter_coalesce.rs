use super::*;

#[derive(Clone, Copy)]
pub(super) struct InterCoalesce {
    pub(super) roles: u8,
    pub(super) minimum_side: usize,
    pub(super) trace: bool,
    pub(super) shadow: bool,
    pub(super) preserve_analysis: bool,
}

impl InterCoalesce {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        (crate::scoped_once!(Option<InterCoalesce>, || {
            let raw = crate::preset::tuning_var("R235_COALESCE").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let minimum_side = match fields.next()? {
                "16" => CTU / 2,
                "32" => CTU,
                _ => return None,
            };
            let mode = fields.next();
            Some(Self {
                roles,
                minimum_side,
                trace: crate::preset::tuning_var_os("R235_COALESCE_TRACE").is_some(),
                shadow: matches!(mode, Some("shadow" | "replay-shadow")),
                preserve_analysis: matches!(mode, Some("replay" | "replay-shadow")),
            })
        }))
        .filter(|policy| policy.roles & role != 0)
    }
}

pub(super) fn coalesced_inter(tree: &Tree, side: usize) -> Option<Tree> {
    let Tree::Split(children) = tree else { return None; };
    let parts = children.each_ref().map(|child| match child.as_deref()? {
        Tree::Temporal(unit) if unit.transform.is_none() && unit.partition.is_none() => Some(unit.as_ref()),
        _ => None,
    });
    let [Some(top_left), Some(top_right), Some(bottom_left), Some(bottom_right)] = parts else {
        return None;
    };
    let units = [top_left, top_right, bottom_left, bottom_right];
    if units[1..].iter().any(|unit| {
        unit.vector != top_left.vector || unit.future != top_left.future
            || unit.lists != top_left.lists || unit.older != top_left.older
            || unit.b_indices != top_left.b_indices
    }) {
        return None;
    }
    let samples = std::array::from_fn(|component| {
        let length = side >> usize::from(component != 0);
        let half = length / 2;
        let mut plane = vec![0; length * length];
        for ((dx, dy), unit) in CHILDREN.into_iter().zip(units) {
            for (row, values) in unit.samples[component].chunks_exact(half).enumerate() {
                let at = (dy * half + row) * length + dx * half;
                plane[at..at + half].copy_from_slice(values);
            }
        }
        plane
    });
    let transform = units.iter().any(|unit| unit.coded()).then(|| {
        Box::new(TransformTree::Split {
            children: Box::new(units.map(|unit| TransformTree::Leaf(unit.blocks.clone().map(Some)))),
            chroma: [None, None],
        })
    });
    let errors = std::array::from_fn(|c| units.iter().map(|unit| unit.errors[c]).sum());
    let blocks = std::array::from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false });
    Some(Tree::Temporal(Box::new(TemporalUnit {
        b_rectangles: None,
        vector: top_left.vector, future: top_left.future, older: top_left.older,
        lists: top_left.lists, b_indices: top_left.b_indices, blocks, partition: None,
        transform, samples, errors, cost: tree.cost(),
    })))
}

#[cfg(test)]
#[test]
fn coalescing_keeps_all_four_rasters_and_refuses_a_changed_reference() {
    use std::array::from_fn;
    let children = from_fn(|index| {
        let (dx, dy) = CHILDREN[index];
        let samples = [vec![(dy * 2 + dx) as u8; 64], vec![127; 16], vec![129; 16]];
        let blocks = from_fn(|_| Block { coefficients: None, scan: Scan::Diagonal, skip: false });
        Some(Box::new(Tree::Temporal(Box::new(TemporalUnit {
            b_rectangles: None,
            vector: Vector { x: 1, y: -8 }, future: Vector::ZERO, older: false,
            lists: 1, b_indices: [0, 0], blocks, partition: None, transform: None,
            samples, errors: [1, 2, 3], cost: 5,
        }))))
    });
    let mut tree = Tree::Split(children);
    let Some(Tree::Temporal(merged)) = coalesced_inter(&tree, 16) else {
        panic!("four compatible inter children should coalesce");
    };
    assert_eq!(merged.errors, [4, 8, 12]);
    assert_eq!(merged.samples[0].len(), 256);
    for (index, &(dx, dy)) in CHILDREN.iter().enumerate() {
        assert_eq!(merged.samples[0][dy * 8 * 16 + dx * 8], index as u8);
    }
    assert!(merged.samples[1].iter().all(|&value| value == 127));
    let Tree::Split(children) = &mut tree else { unreachable!() };
    let Some(Tree::Temporal(child)) = children[1].as_deref_mut() else { unreachable!() };
    child.older = true;
    assert!(coalesced_inter(&tree, 16).is_none());
    let Tree::Split(children) = &mut tree else { unreachable!() };
    let Some(Tree::Temporal(child)) = children[1].as_deref_mut() else { unreachable!() };
    child.older = false;
    child.blocks[0].coefficients = Some(Coefficients::N8(CoeffBuf::new([[1; 8]; 8])));
    let alternative = coalesced_inter(&tree, 16).unwrap();
    let at_root = |tree| Tree::Split([Some(Box::new(tree)), None, None, None]);
    let original_qp = coalesce_qp_layout(&at_root(tree), [0, 0]);
    let merged_qp = coalesce_qp_layout(&at_root(alternative), [0, 0]);
    assert_eq!(original_qp[0], 0);
    assert_eq!(merged_qp[0], 1);
}

pub(super) fn coalesce_slot(tree: &mut Tree, child: Option<usize>) -> Option<&mut Tree> {
    if let Some(child) = child {
        let Tree::Split(children) = tree else { return None; };
        children[child].as_deref_mut()
    } else {
        Some(tree)
    }
}

pub(super) fn coalesce_qp_layout(tree: &Tree, origin: [usize; 2]) -> [u8; 16] {
    let mut current = 0;
    let mut map = [0; 16];
    tree.update_group_qps(origin, CTU, 1, &mut current, &mut map);
    map
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn copy_ctu_depths(&self, [x, y]: [usize; 2], output: &mut [u8]) {
        let plane = &self.planes[0];
        let width = (plane.stride - x).min(CTU) / MIN_CU;
        for row in (y..(y + CTU).min(plane.rows)).step_by(MIN_CU) {
            let start = self.index(x, row);
            output[start..start + width].copy_from_slice(&self.depths[start..start + width]);
        }
    }

    pub(super) fn coalesce_inter_cu(
        &mut self, tree: &mut Tree, origin: [usize; 2], contexts: &Contexts, range: u16,
        delta: Option<i32>, poc: u8, policy: InterCoalesce,
    ) {
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        let mut rate = None;
        let mut qp_layout = None;
        for child in [None, Some(0), Some(1), Some(2), Some(3)] {
            let (xy, side) = child.map_or((origin, CTU), |index| {
                let (dx, dy) = CHILDREN[index];
                ([origin[0] + dx * CTU / 2, origin[1] + dy * CTU / 2], CTU / 2)
            });
            if side < policy.minimum_side {
                return;
            }
            let Some(candidate) = coalesce_slot(tree, child).and_then(|branch| coalesced_inter(branch, side))
            else {
                continue;
            };
            let depth = (CTU / side).ilog2() as u8;
            let original_qp_layout = delta.filter(|&value| value != 0)
                .map(|_| *qp_layout.get_or_insert_with(|| coalesce_qp_layout(tree, origin)));
            let before = *rate.get_or_insert_with(|| count(self, tree));
            let old = std::mem::replace(coalesce_slot(tree, child).unwrap(), candidate);
            // A merged CU signals its QP for all four children. A leading
            // residual-free child may have used the incoming QP before merging.
            if original_qp_layout.is_some_and(|layout| layout != coalesce_qp_layout(tree, origin)) {
                *coalesce_slot(tree, child).unwrap() = old;
                if policy.trace {
                    eprintln!("R235_COALESCE_QP\t{poc}\t{}\t{}\t{side}", xy[0], xy[1]);
                }
                continue;
            }
            self.mark(xy[0], xy[1], side, [1; 4], depth);
            let after = count(self, tree);
            let commit = after < before && !policy.shadow;
            if policy.trace {
                eprintln!("R235_COALESCE\t{poc}\t{}\t{}\t{side}\t{before}\t{after}\t{}",
                          xy[0], xy[1], u8::from(commit));
            }
            if commit {
                rate = Some(after);
                if child.is_none() {
                    return;
                }
            } else {
                *coalesce_slot(tree, child).unwrap() = old;
                self.mark(xy[0], xy[1], side, [1; 4], depth + 1);
            }
        }
    }
}
