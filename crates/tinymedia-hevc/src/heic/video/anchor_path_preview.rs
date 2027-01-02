use super::*;

// The benchmark inspects one decoded input window and reuses the existing
// low-resolution motion costs for every feasible anchor interval.
pub(crate) struct AnchorPathPreview {
    pub(super) size: [usize; 2],
    pub(super) pictures: Vec<ProxyPicture>,
}

impl AnchorPathPreview {
    pub(crate) fn new(size: [usize; 2]) -> Self {
        Self { size, pictures: Vec::new() }
    }

    pub(crate) fn push(&mut self, luma: &[u8]) {
        self.pictures.push(ProxyPicture::new(luma, self.size[0], self.size));
    }

    pub(crate) fn len(&self) -> usize {
        self.pictures.len()
    }

    pub(crate) fn write_costs(&self, output: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut lookahead = HierarchyLookahead::new(&self.pictures, 14);
        let mut branches = vec![None; self.pictures.len().pow(2)];
        writeln!(output, "frames\t{}", self.pictures.len())?;
        for start in 0..self.pictures.len() - 1 {
            let last = (start + 32).min(self.pictures.len() - 1);
            for end in (start + 3)..=last {
                let previous = start.checked_sub(2);
                let anchor = lookahead.past(start, end, previous, None);
                let interior = lookahead.branch(start, end, 120, &mut branches);
                writeln!(output, "interval\t{start}\t{end}\t{anchor}\t{interior}")?;
            }
        }
        Ok(())
    }
}
