use std::time::Duration;

use pentimento::solver::CLOCK_EXACT_EMPTIES;

const MOVE_OVERHEAD: Duration = Duration::from_millis(25);
// Leave time for the first expensive proof and the remaining endgame moves.
const ENDGAME_RESERVE: Duration = Duration::from_millis(350);

pub(super) struct Budget {
    pub soft: Duration,
    pub hard: Duration,
    pub exact: Duration,
}

pub(super) fn allocate(empties: u32, remaining: Duration, increment: Duration) -> Budget {
    let available = remaining.saturating_sub(MOVE_OVERHEAD);
    let search_moves = empties.saturating_sub(CLOCK_EXACT_EMPTIES).div_ceil(2);
    let (spendable, moves) = if search_moves > 0 {
        let reserve = ENDGAME_RESERVE.min(available - available / 4);
        (available - reserve, search_moves.max(3))
    } else {
        (available, empties.div_ceil(2).max(1))
    };
    let soft = (spendable / moves)
        .saturating_add(increment - increment / 4)
        .min(spendable);
    let hard = soft
        .saturating_mul(2)
        .min((available / 4).max(soft))
        .min(spendable);

    if search_moves > 0 {
        return Budget {
            soft,
            hard,
            exact: Duration::ZERO,
        };
    }

    // Each later proof starts at least two placements closer to the end in ordinary play.
    let rounds = (CLOCK_EXACT_EMPTIES - empties) / 2;
    let exact = ((available / 2).min(ENDGAME_RESERVE) / 4u32.pow(rounds)).max(hard / 2);
    Budget {
        soft: soft.max(exact + exact / 6),
        hard: hard.max(exact + exact / 3),
        exact,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xot_clock_shares_time_until_the_solver_and_preserves_the_reserve() {
        let budget = allocate(52, Duration::from_secs(3), Duration::ZERO);
        assert_eq!(budget.soft.as_micros(), 154_411);
        assert_eq!(budget.hard, budget.soft * 2);
        assert!(budget.exact.is_zero());

        let budget = allocate(19, Duration::from_millis(500), Duration::from_secs(1));
        assert_eq!(budget.hard, Duration::from_millis(125));
        assert!(budget.soft <= budget.hard);
    }

    #[test]
    fn endgame_budget_prioritizes_the_first_proof_and_leaves_time_for_fallback() {
        let bank = Duration::from_millis(375);
        let first = allocate(18, bank, Duration::ZERO);
        let later = allocate(16, bank, Duration::ZERO);
        assert_eq!(first.exact, Duration::from_millis(175));
        assert!(first.exact < first.soft && first.soft < first.hard);
        assert!(later.exact < first.exact);
        assert!(first.hard < bank - MOVE_OVERHEAD);
        for empties in 0..=64 {
            for millis in [0, 20, 26, 100, 1_000, 8_000] {
                let bank = Duration::from_millis(millis);
                let budget = allocate(empties, bank, Duration::from_millis(80));
                assert!(budget.soft <= budget.hard);
                assert!(budget.exact <= budget.hard);
                assert!(budget.hard <= bank.saturating_sub(MOVE_OVERHEAD));
            }
        }
    }
}
