# BONAFIDE AI American Football Predictor

A separate NFL + NCAA FBS game-total and team-total predictor. It does not modify the soccer or basketball projects.

## Data sources
- NFL: public schedules and completed game scores from nflverse.
- NCAA FBS: CollegeFootballData API. Its free tier advertises 1,000 calls/month and historical game data.

## One-time setup
1. Create a free account and request an API key at https://collegefootballdata.com/.
2. In this GitHub repository open **Settings → Secrets and variables → Actions → New repository secret**.
3. Name the secret exactly `CFBD_API_KEY` and paste your key as its value.
4. Open **Actions → Update American Football Predictions → Run workflow**.

NFL data does not require the college key. Without it, NCAA is clearly marked unavailable; the system will not invent college fixtures.

## Publish the dashboard
In repository **Settings → Pages**, select **Deploy from a branch**, choose `main` and folder `/(root)`, then Save. The dashboard uses the root `index.html`.

## Betting-line workflow
Each upcoming game can show model projections for:
- Full-game total points
- Away-team total points
- Home-team total points

Enter the actual sportsbook line in each field. The dashboard returns OVER, UNDER, or PASS. A volatility buffer prevents recommendations when the projected edge is too small. Bookmaker odds are not supplied.

## Model notes
The baseline blends each team's most recent five completed game scores and points allowed, with greater weight on the team's own scoring and a modest home-field adjustment. NFL and NCAA histories are kept separate. Projections are withheld when either team has fewer than three recent completed games. Model confidence is a data-quality indicator, not a verified probability of winning a bet. Track settled results before relying on recommendations.
