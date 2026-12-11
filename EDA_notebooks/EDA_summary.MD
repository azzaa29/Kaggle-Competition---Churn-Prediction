# EDA summary

## Data
- Event logs from a music streaming service (Sparkify-like): one row = one user action, not one user.
- Period: Oct 1 – Nov 20, 2018, same for train and test.
- Train: 17.5M rows, 19,140 users. Test: 4.4M rows, 2,903 real users + 1 fake one.
- No users in common between train and test → validation must split by user.
- Useless or redundant columns: `firstName`, `lastName` (generated, no signal), `ts` (same as `time`), `status` and `method` (depend on `page`).

## Fake user in the test
- All non logged-in events (650k `Logged Out` + 3k `Guest`) belong to a single `userId`: **1261737**.
- He has no `Logged In` events at all, so he's not a real user, just anonymous traffic. He's also the reason for the ~15% missing values in the test.
- → Keep only `Logged In` events in the test, and give 1261737 a default prediction in the submission.

## Target
- In the train, churn = `Cancellation Confirmation` page: 4,271 users out of 19,140 (22%) cancel in 50 days.
- In the test, the cancellation pages don't exist.
- Days between the last event and Nov 20 (median): train churners 27, train non-churners 4, test 2. Test users are still active at the end, so nobody has cancelled yet.
- → The target is churn in the **10 days after Nov 20**. We can't train on "who cancelled in the train" with the full history, because the model would just learn "inactive = churner". We simulate the test inside the train with **cutoff dates**.

## How many users churn in 10 days
| Cutoff | Alive users | 10-day churn rate | Recently active (last 14 days) | Their churn rate |
|---|---|---|---|---|
| Oct 15 | 14,832 | 5.6% | 14,832 | 5.6% |
| Oct 25 | 15,571 | 5.2% | 14,096 | 5.5% |
| Nov 5 | 15,433 | 4.8% | 13,283 | 5.3% |
| Nov 10 | 15,276 | 4.3% | 13,009 | 4.8% |

- About 5% of alive users churn in 10 days → very imbalanced classes. That's why the metric is balanced accuracy, and why a 0.5 threshold won't work.
- The rate goes down over time. Dormant users (alive but inactive) pile up and explain part of the drop, but not all of it.
- → Validate and pick the threshold on the most recent cutoffs (Nov 10), the closest to the test.

## Activity before cancelling
- Compared churners and non-churners in the 20 days before a reference date (cancellation for churners, a random cancellation date for non-churners).
- At first churners looked *more* active than non-churners. Comparing them only with non-churners who were also active right before the reference date, the curves basically overlap.
- Churners don't slowly fade out before cancelling: the curves are flat.
- To cancel you have to open the app, while dormant users just stop using it without cancelling.
- → Churn here is an active cancellation, not silent inactivity. Low activity ≠ churn, and recency may even work "backwards".

## What churners do differently (share of each page)
| Page | Non-churners | Churners | Difference |
|---|---|---|---|
| Downgrade | 0.48% | 0.76% | +57% |
| Thumbs Down | 0.96% | 1.21% | +26% |
| Roll Advert | 3.11% | 3.90% | +25% |
| Thumbs Up | 4.41% | 3.86% | −12% |
| Add Friend | 1.52% | 1.44% | ≈ |
| Add to Playlist | 2.24% | 2.17% | ≈ |

- What matters is how much they're enjoying the service, not how much they use it.
- → Good feature candidates: shares of Downgrade, Thumbs Down, Roll Advert, Thumbs Up.

## User characteristics
- **Level**: paid users churn more than free ones (25.5% vs 17.8%), probably because they actually have something to cancel.
- **Gender**: no difference (21.9% vs 22.7%).
- **Tenure**: no difference. The 10-day churn rate is ~5% for every tenure group at the cutoff. The 0–7 days group is higher (8.5%) but it's only 117 cases.
- **Location and device**: no difference. Churn is ~22% for every operating system and browser (chi-square p = 0.65 OS, 0.72 browser, 0.72 state); the highest state (DC, 27.6%) is just chance with ~50 states. → Not used as features.
- Fun fact: many users signed up after Oct 1, so most of the user base is pretty new.

## Takeaways for the model
1. Clean the test: keep `Logged In` only, default prediction for user 1261737.
2. Build the training set with cutoffs (last one Nov 10): features only from events before the cutoff, only alive users, label = cancels within 10 days.
3. Use rates and fixed windows instead of absolute counts, since the observed history is shorter in the train than in the test.
4. Focus features on *what* users do (downgrades, thumbs, ads, level), not just how much.
5. Validate on the latest cutoff, split by user, and tune the threshold for balanced accuracy.