
-- 1. Total matches
SELECT COUNT(*) AS total_matches
FROM fact_match;

-- 2. Duplicate match IDs
SELECT match_id, COUNT(*)
FROM fact_match
GROUP BY match_id
HAVING COUNT(*) > 1;

-- 3. Matches without a home team
SELECT COUNT(*) AS missing_home_team
FROM fact_match
WHERE home_team_id IS NULL;

-- 4. Matches without an away team
SELECT COUNT(*) AS missing_away_team
FROM fact_match
WHERE away_team_id IS NULL;

-- 5. Matches where home and away teams are identical
SELECT COUNT(*) AS same_team_matches
FROM fact_match
WHERE home_team_id = away_team_id;

-- 6. Invalid negative full-time scores
SELECT COUNT(*) AS invalid_scores
FROM fact_match
WHERE home_goals_ft < 0
   OR away_goals_ft < 0;

-- 7. Matches without kickoff dates
SELECT COUNT(*) AS missing_kickoff
FROM fact_match
WHERE kickoff_utc IS NULL;

-- 8. Matches with invalid team references
SELECT COUNT(*) AS invalid_team_references
FROM fact_match m
LEFT JOIN dim_team h ON m.home_team_id = h.team_id
LEFT JOIN dim_team a ON m.away_team_id = a.team_id
WHERE h.team_id IS NULL
   OR a.team_id IS NULL;

-- 9. Total goals
SELECT COUNT(*) AS total_goals
FROM fact_goal;

-- 10. Goals without matching matches
SELECT COUNT(*) AS orphan_goals
FROM fact_goal g
LEFT JOIN fact_match m ON g.match_id = m.match_id
WHERE m.match_id IS NULL;
