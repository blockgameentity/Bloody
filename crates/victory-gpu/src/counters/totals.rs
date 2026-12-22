//! Every stage timer's time and calls so far, over all threads (`crate::ab` takes the difference of two).

use super::{HISTS, STAGE_NAMES, hist::Summary};

pub(crate) fn stage_totals() -> Vec<(String, u64, u64)> {
    STAGE_NAMES
        .iter()
        .enumerate()
        .filter_map(|(s, name)| {
            let mut sum = Summary::new();
            HISTS[s].iter().for_each(|h| h.merge_into(&mut sum));
            (sum.count > 0).then(|| ((*name).to_owned(), sum.sum, sum.count))
        })
        .collect()
}
