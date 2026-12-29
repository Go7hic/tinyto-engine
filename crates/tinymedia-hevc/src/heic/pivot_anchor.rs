#[derive(Clone, Copy)]
struct PivotAnchor {
    qp_delta: i8,
    future_only: bool,
}

fn pivot_anchor(poc: u8) -> Option<PivotAnchor> {
    let (position, setting) = (crate::scoped_once!(Option<(u8, PivotAnchor)>, || {
        let value = crate::preset::tuning_var("R162_PIVOT").ok()?;
        let mut fields = value.split(',');
        let position = fields.next()?.parse().ok()?;
        let qp_delta = fields.next()?.parse().ok()?;
        let future_only = match fields.next()? {
            "both" => false,
            "future" => true,
            _ => return None,
        };
        fields.next().is_none().then_some((position, PivotAnchor { qp_delta, future_only }))
    }))?;
    (position == poc).then_some(setting)
}
