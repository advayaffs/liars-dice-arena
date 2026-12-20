# Liar's Dice: solving a small bluffing game

**Question.** In a two-player Liar's Dice with one three-sided die each, who has the edge, and how often should you bid a face you don't hold?

**Answer.** The second player wins 1/9 of a unit per round with best play. CFR+ pins this down to six decimal places in 10,000 iterations, where plain CFR is still 0.0004 away. In the solved strategy, the opener names a face he doesn't hold 34% to 58% of the time, depending on his die.

## The game

Each player privately rolls a die showing 1, 2 or 3. Player 1 opens with a bid such as "at least one 2" across both dice. Each later bid must be higher, first by quantity and then by face, up to "at least two 3s". Instead of raising, a player can call. If the last bid was true, the caller loses 1 unit. If it was false, the bidder loses 1. There are 9 deals and 6 possible bids.

## Results

| Iterations | CFR exploitability | CFR+ exploitability |
|---:|---:|---:|
| 10 | 0.180 | 0.048 |
| 100 | 0.037 | 0.00069 |
| 1,000 | 0.0037 | 0.000007 |
| 10,000 | 0.00037 | 0.0000001 |

Exploitability is the average of what a perfect opponent could win in each seat. Player 1's value is bounded above by his best response and below by minus player 2's. After 10,000 CFR+ iterations, both bounds read -0.111111, which matches -1/9. That is a numerical result. I have not proved it.

**Opening bids in the solved strategy**

| Your die | Names another face | Most common opening |
|---:|---:|---|
| 1 | 33.8% | at least one 1 (47%) |
| 2 | 47.2% | at least one 1 (33%) or one 2 (31%) |
| 3 | 58.2% | at least one 1 (43%) or one 3 (42%) |

"At least one 1" is a cheap bid that is often true and gives away little, so all three dice use it. The game can have more than one equilibrium, so these exact mixes are one solution, not the only one.

## Method

- **Information sets:** your own die plus the public list of bids.
- **CFR:** at each information set, keep a running total of how much better each action would have done than the current mix, and play actions in proportion to their positive totals.
- **CFR+:** reset negative totals to zero, weight later iterations more in the average, and let the players update in turn (Tammelin, 2014).
- **Best response:** for each die, choose the move with the highest value given what the opponent's bids reveal about his die. This is exact, with no sampling.

## Run

```bash
python liars_dice.py                  # about 25 seconds
python liars_dice.py --play --seed 7  # then play the CFR+ strategy
pip install pytest && pytest -q
```

The tests check the rules, check that no random strategy beats the best response, check that the game value lies between the two best-response bounds, and confirm that CFR+ converges faster than CFR.

## Limitations

Real Liar's Dice uses five six-sided dice per player and wild ones. That game is far too large to walk in full and needs sampling and abstraction.
