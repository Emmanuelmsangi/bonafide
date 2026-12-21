# BONAFIDE AI American Football Predictor

A separate NFL + NCAA FBS game-total and team-total predictor. It does not modify the soccer or basketball projects.

## Data sources
- NFL: public schedules and completed game scores from nflverse.
- NFL and NCAA FBS: ESPN public scoreboard and completed-game results. No paid API key is required by the current workflow.

## One-time setup
1. Open **Actions → Update American Football Predictions → Run workflow** to refresh the report manually. The workflow also runs automatically each day.

No API key or paid subscription is required for the current ESPN-based feed.

## Publish the dashboard
In repository **Settings → Pages**, select **Deploy from a branch**, choose `main` and folder `/(root)`, then Save. The dashboard uses the root `index.html`.

## Betting-line workflow
Each upcoming game can show model projections for:
- Full-game total points
- Away-team total points
- Home-team total points

Enter the actual sportsbook line in each field. The dashboard returns OVER, UNDER, or PASS. A volatility buffer prevents recommendations when the projected edge is too small. Bookmaker odds are not supplied.

## Model notes
The model blends each team's most recent five completed game scores and points allowed with separate NFL/NCAA Elo ratings, opponent scoring defense, and home-field adjustment. NFL and NCAA histories are kept separate. Projections are withheld when either team has fewer than three recent completed games. The daily dashboard displays up to ten eligible fixtures. OVER/UNDER buffers are raised when recent walk-forward score errors indicate greater uncertainty. Winner estimates and data-confidence scores are not verified probabilities of winning a bet. The tracker reports NFL and NCAA results separately; allow a meaningful number of settled games before judging performance. The system does not currently ingest live injury, quarterback, or weather feeds, so check team news before using a sportsbook line.
