from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd


WEEK_MAP = {
    "Wildcard": 19,
    "WildCard": 19,
    "Division": 20,
    "Conference": 21,
    "Superbowl": 22,
    "SuperBowl": 22,
}

# Escenari A: només dades esportives, ratxes, descans i clima (sense apostes)
SPORTS_NUM_FEATURES = [
    "elo_home_pre",
    "elo_away_pre",
    "elo_diff",
    "elo_home_win_prob",
    "home_win_rate_5",
    "away_win_rate_5",
    "diff_win_rate_5",
    "home_win_rate_10",
    "away_win_rate_10",
    "diff_win_rate_10",
    "home_pt_diff_5",
    "away_pt_diff_5",
    "diff_pt_diff_5",
    "home_pt_diff_10",
    "away_pt_diff_10",
    "diff_pt_diff_10",
    "home_pts_for_5",
    "home_pts_against_5",
    "away_pts_for_5",
    "away_pts_against_5",
    "off_def_edge_5",
    "home_season_win_pct",
    "away_season_win_pct",
    "diff_season_win_pct",
    "home_season_pt_diff",
    "away_season_pt_diff",
    "diff_season_pt_diff",
    "home_streak",
    "away_streak",
    "streak_diff",
    "home_venue_win_rate_8",
    "away_venue_win_rate_8",
    "h2h_home_win_rate_5",
    "home_rest_days",
    "away_rest_days",
    "rest_diff",
    "week_num",
    "schedule_season",
    "weather_temperature",
    "weather_wind_mph",
    "weather_humidity",
]

SPORTS_BIN_FEATURES = [
    "schedule_playoff",
    "stadium_neutral",
    "is_division_game",
    "is_conference_game",
    "home_short_week",
    "away_short_week",
    "home_bye_week",
    "away_bye_week",
    "is_indoor",
    "has_adverse_weather",
    "is_cold_game",
    "is_windy_game",
]

# Escenari B: afegim les quotes pre-partit del mercat
MARKET_NUM_FEATURES = [
    "home_spread",
    "spread_signed_sqrt",
    "abs_spread",
    "over_under_line",
    "implied_home_pts",
    "implied_away_pts",
    "market_implied_prob",
    "market_elo_diff",
]

MARKET_BIN_FEATURES = [
    "home_is_favorite",
]

SCENARIO_A_FEATURES = SPORTS_NUM_FEATURES + SPORTS_BIN_FEATURES
SCENARIO_B_FEATURES = SPORTS_NUM_FEATURES + MARKET_NUM_FEATURES + SPORTS_BIN_FEATURES + MARKET_BIN_FEATURES

# Subconjunt compacte amb els senyals principals (menys soroll)
CORE_NUM_FEATURES = [
    "home_spread",
    "market_implied_prob",
    "spread_signed_sqrt",
    "elo_diff",
    "elo_home_win_prob",
    "diff_pt_diff_10",
    "diff_win_rate_10",
    "off_def_edge_5",
    "rest_diff",
    "over_under_line",
    "market_elo_diff",
]

CORE_BIN_FEATURES = [
    "stadium_neutral",
    "schedule_playoff",
    "is_division_game",
    "is_indoor",
    "has_adverse_weather",
]


def _parse_week(val):
    s = str(val).strip()
    if s in WEEK_MAP:
        return float(WEEK_MAP[s])
    try:
        return float(int(s))
    except ValueError:
        return np.nan


def _elo_expected(elo_a, elo_b):
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def load_raw_data(data_dir="../data"):
    data_path = Path(data_dir)
    scores = pd.read_csv(data_path / "spreadspoke_scores.csv")
    teams = pd.read_csv(data_path / "nfl_teams.csv")
    return scores, teams


def build_feature_dataset(
    data_dir="../data",
    elo_init=1500.0,
    elo_k=20.0,
    elo_hfa=55.0,
    season_reversion=0.25,
):
    """Construeix el dataset amb variables pre-partit ordenades cronològicament."""
    scores, teams = load_raw_data(data_dir)

    df = scores.copy()
    df["orig_idx"] = np.arange(len(df))
    df["schedule_date_dt"] = pd.to_datetime(df["schedule_date"])
    df = df.sort_values(["schedule_date_dt", "orig_idx"]).reset_index(drop=True)

    # Unifiquem franquícies que han canviat de ciutat o nom usant nfl_teams.csv
    name_to_id = dict(zip(teams["team_name"], teams["team_id"]))
    name_to_conf = dict(zip(teams["team_name"], teams["team_conference"]))
    name_to_div = dict(zip(teams["team_name"], teams["team_division"]))
    name_to_conf_pre = dict(zip(teams["team_name"], teams["team_conference_pre2002"]))
    name_to_div_pre = dict(zip(teams["team_name"], teams["team_division_pre2002"]))

    df["home_team_id"] = df["team_home"].map(name_to_id)
    df["away_team_id"] = df["team_away"].map(name_to_id)

    def _get_conf_div(row, side):
        name = row[f"team_{side}"]
        if row["schedule_season"] < 2002:
            conf = name_to_conf_pre.get(name, np.nan)
            div = name_to_div_pre.get(name, np.nan)
            if pd.isna(conf):
                conf = name_to_conf.get(name, np.nan)
            if pd.isna(div):
                div = name_to_div.get(name, np.nan)
        else:
            conf = name_to_conf.get(name, np.nan)
            div = name_to_div.get(name, np.nan)
        return conf, div

    h_cd = df.apply(lambda r: _get_conf_div(r, "home"), axis=1)
    a_cd = df.apply(lambda r: _get_conf_div(r, "away"), axis=1)
    df["home_conf"] = [x[0] for x in h_cd]
    df["home_div"] = [x[1] for x in h_cd]
    df["away_conf"] = [x[0] for x in a_cd]
    df["away_div"] = [x[1] for x in a_cd]

    df["is_conference_game"] = (df["home_conf"].notna() & (df["home_conf"] == df["away_conf"])).astype(int)
    df["is_division_game"] = (df["home_div"].notna() & (df["home_div"] == df["away_div"])).astype(int)

    # Alguns registres de 1979-1985 tenen un espai en blanc en lloc de NaN
    df["over_under_line"] = pd.to_numeric(df["over_under_line"], errors="coerce")

    # Convertim spread_favorite a home_spread (negatiu = local favorit, positiu = local underdog)
    home_spread = np.full(len(df), np.nan, dtype=float)
    fav_id = df["team_favorite_id"].values
    sp_fav = df["spread_favorite"].values
    h_ids = df["home_team_id"].values
    a_ids = df["away_team_id"].values

    for i in range(len(df)):
        if pd.isna(fav_id[i]) or pd.isna(sp_fav[i]):
            continue
        if fav_id[i] == "PICK":
            home_spread[i] = 0.0
        elif fav_id[i] == h_ids[i]:
            home_spread[i] = float(sp_fav[i])
        elif fav_id[i] == a_ids[i]:
            home_spread[i] = -float(sp_fav[i])

    df["home_spread"] = home_spread
    df["abs_spread"] = np.abs(df["home_spread"])
    df["spread_signed_sqrt"] = np.sign(df["home_spread"]) * np.sqrt(np.abs(df["home_spread"]))
    df["home_is_favorite"] = np.where(df["home_spread"].isna(), np.nan, (df["home_spread"] < 0).astype(float))
    df["market_implied_prob"] = np.where(
        df["home_spread"].isna(), np.nan, 1.0 / (1.0 + 10.0 ** (df["home_spread"] / 13.5))
    )
    df["implied_home_pts"] = (df["over_under_line"] - df["home_spread"]) / 2.0
    df["implied_away_pts"] = (df["over_under_line"] + df["home_spread"]) / 2.0

    # Variables de calendari i meteorologia
    df["week_num"] = df["schedule_week"].apply(_parse_week)
    df["schedule_playoff"] = df["schedule_playoff"].astype(int)
    df["stadium_neutral"] = df["stadium_neutral"].astype(int)

    w_detail = df["weather_detail"].fillna("").str.lower()
    df["is_indoor"] = (w_detail.str.contains("indoor") | w_detail.str.contains("closed")).astype(int)
    df["has_adverse_weather"] = (
        w_detail.str.contains("rain") | w_detail.str.contains("snow") | w_detail.str.contains("fog")
    ).astype(int)
    df["is_cold_game"] = np.where(df["weather_temperature"].isna(), np.nan, (df["weather_temperature"] < 40).astype(float))
    df["is_windy_game"] = np.where(df["weather_wind_mph"].isna(), np.nan, (df["weather_wind_mph"] >= 15).astype(float))

    # Estat acumulat per equip (s'actualitza sempre DESPRÉS de cada partit)
    elo = defaultdict(lambda: elo_init)
    last_season = {}
    last_date = {}
    recent_5 = defaultdict(lambda: deque(maxlen=5))
    recent_10 = defaultdict(lambda: deque(maxlen=10))
    home_venue_8 = defaultdict(lambda: deque(maxlen=8))
    away_venue_8 = defaultdict(lambda: deque(maxlen=8))
    h2h_5 = defaultdict(lambda: deque(maxlen=5))
    season_stats = defaultdict(lambda: [0.0, 0.0, 0])
    streak = defaultdict(int)

    n = len(df)
    cols_to_fill = [
        "elo_home_pre", "elo_away_pre", "elo_diff", "elo_home_win_prob",
        "home_win_rate_5", "away_win_rate_5", "diff_win_rate_5",
        "home_win_rate_10", "away_win_rate_10", "diff_win_rate_10",
        "home_pt_diff_5", "away_pt_diff_5", "diff_pt_diff_5",
        "home_pt_diff_10", "away_pt_diff_10", "diff_pt_diff_10",
        "home_pts_for_5", "home_pts_against_5", "away_pts_for_5", "away_pts_against_5",
        "home_season_win_pct", "away_season_win_pct", "diff_season_win_pct",
        "home_season_pt_diff", "away_season_pt_diff", "diff_season_pt_diff",
        "home_streak", "away_streak", "streak_diff",
        "home_venue_win_rate_8", "away_venue_win_rate_8", "h2h_home_win_rate_5",
        "home_rest_days", "away_rest_days", "rest_diff",
        "home_short_week", "away_short_week", "home_bye_week", "away_bye_week",
    ]
    feat_arrays = {c: np.full(n, np.nan, dtype=float) for c in cols_to_fill}

    seasons = df["schedule_season"].values
    dates = df["schedule_date_dt"].values
    weeks = df["week_num"].values
    neutrals = df["stadium_neutral"].values
    s_home = df["score_home"].values
    s_away = df["score_away"].values

    for i in range(n):
        h, a = h_ids[i], a_ids[i]
        season = int(seasons[i])
        gdate = pd.Timestamp(dates[i])
        wk = weeks[i]
        is_neutral = int(neutrals[i])

        # Al començar temporada nova acostem l'Elo cap a 1500 i reiniciem el balanç anual
        for team in (h, a):
            if team in last_season and last_season[team] < season:
                elo[team] = (1.0 - season_reversion) * elo[team] + season_reversion * elo_init
                season_stats[team] = [0.0, 0.0, 0]
            last_season[team] = season

        # Guardem totes les variables amb la informació disponible abans del partit
        eh, ea = elo[h], elo[a]
        hfa_adj = 0.0 if is_neutral == 1 else elo_hfa
        e_prob = _elo_expected(eh + hfa_adj, ea)

        feat_arrays["elo_home_pre"][i] = eh
        feat_arrays["elo_away_pre"][i] = ea
        feat_arrays["elo_diff"][i] = eh - ea
        feat_arrays["elo_home_win_prob"][i] = e_prob

        if len(recent_5[h]) > 0:
            h_wr5, h_pd5, h_pf5, h_pa5 = np.array(recent_5[h]).mean(axis=0)
        else:
            h_wr5 = h_pd5 = h_pf5 = h_pa5 = np.nan

        if len(recent_5[a]) > 0:
            a_wr5, a_pd5, a_pf5, a_pa5 = np.array(recent_5[a]).mean(axis=0)
        else:
            a_wr5 = a_pd5 = a_pf5 = a_pa5 = np.nan

        feat_arrays["home_win_rate_5"][i] = h_wr5
        feat_arrays["away_win_rate_5"][i] = a_wr5
        feat_arrays["diff_win_rate_5"][i] = h_wr5 - a_wr5
        feat_arrays["home_pt_diff_5"][i] = h_pd5
        feat_arrays["away_pt_diff_5"][i] = a_pd5
        feat_arrays["diff_pt_diff_5"][i] = h_pd5 - a_pd5
        feat_arrays["home_pts_for_5"][i] = h_pf5
        feat_arrays["home_pts_against_5"][i] = h_pa5
        feat_arrays["away_pts_for_5"][i] = a_pf5
        feat_arrays["away_pts_against_5"][i] = a_pa5

        if len(recent_10[h]) > 0:
            arr_h10 = np.array(recent_10[h])
            h_wr10, h_pd10 = arr_h10[:, 0].mean(), arr_h10[:, 1].mean()
        else:
            h_wr10 = h_pd10 = np.nan

        if len(recent_10[a]) > 0:
            arr_a10 = np.array(recent_10[a])
            a_wr10, a_pd10 = arr_a10[:, 0].mean(), arr_a10[:, 1].mean()
        else:
            a_wr10 = a_pd10 = np.nan

        feat_arrays["home_win_rate_10"][i] = h_wr10
        feat_arrays["away_win_rate_10"][i] = a_wr10
        feat_arrays["diff_win_rate_10"][i] = h_wr10 - a_wr10
        feat_arrays["home_pt_diff_10"][i] = h_pd10
        feat_arrays["away_pt_diff_10"][i] = a_pd10
        feat_arrays["diff_pt_diff_10"][i] = h_pd10 - a_pd10

        hw, hpd_s, hg = season_stats[h]
        aw, apd_s, ag = season_stats[a]
        h_swp = hw / hg if hg > 0 else np.nan
        a_swp = aw / ag if ag > 0 else np.nan
        h_spd = hpd_s / hg if hg > 0 else np.nan
        a_spd = apd_s / ag if ag > 0 else np.nan

        feat_arrays["home_season_win_pct"][i] = h_swp
        feat_arrays["away_season_win_pct"][i] = a_swp
        feat_arrays["diff_season_win_pct"][i] = h_swp - a_swp
        feat_arrays["home_season_pt_diff"][i] = h_spd
        feat_arrays["away_season_pt_diff"][i] = a_spd
        feat_arrays["diff_season_pt_diff"][i] = h_spd - a_spd

        feat_arrays["home_streak"][i] = float(streak[h])
        feat_arrays["away_streak"][i] = float(streak[a])
        feat_arrays["streak_diff"][i] = float(streak[h] - streak[a])

        feat_arrays["home_venue_win_rate_8"][i] = float(np.mean(home_venue_8[h])) if len(home_venue_8[h]) > 0 else np.nan
        feat_arrays["away_venue_win_rate_8"][i] = float(np.mean(away_venue_8[a])) if len(away_venue_8[a]) > 0 else np.nan

        pair_key = (min(h, a), max(h, a))
        if len(h2h_5[pair_key]) > 0:
            min_wr = float(np.mean(h2h_5[pair_key]))
            feat_arrays["h2h_home_win_rate_5"][i] = min_wr if h == pair_key[0] else (1.0 - min_wr)

        h_rest = float(min((gdate - last_date[h]).days, 21)) if h in last_date else 21.0
        a_rest = float(min((gdate - last_date[a]).days, 21)) if a in last_date else 21.0
        feat_arrays["home_rest_days"][i] = h_rest
        feat_arrays["away_rest_days"][i] = a_rest
        feat_arrays["rest_diff"][i] = h_rest - a_rest
        feat_arrays["home_short_week"][i] = 1.0 if h_rest <= 5 else 0.0
        feat_arrays["away_short_week"][i] = 1.0 if a_rest <= 5 else 0.0
        feat_arrays["home_bye_week"][i] = 1.0 if (h_rest >= 13 and wk > 1) else 0.0
        feat_arrays["away_bye_week"][i] = 1.0 if (a_rest >= 13 and wk > 1) else 0.0

        # Ara sí, actualitzem l'Elo i l'històric amb el resultat real del partit
        sh, sa = float(s_home[i]), float(s_away[i])
        margin = sh - sa
        if margin > 0:
            h_res, a_res = 1.0, 0.0
            winner_elo_diff = (eh + hfa_adj) - ea
        elif margin < 0:
            h_res, a_res = 0.0, 1.0
            winner_elo_diff = ea - (eh + hfa_adj)
        else:
            h_res, a_res = 0.5, 0.5
            winner_elo_diff = 0.0

        mov_mult = np.log(abs(margin) + 1.0) * (2.2 / (0.001 * winner_elo_diff + 2.2))
        delta = elo_k * mov_mult * (h_res - e_prob)
        elo[h] = eh + delta
        elo[a] = ea - delta

        recent_5[h].append((h_res, margin, sh, sa))
        recent_5[a].append((a_res, -margin, sa, sh))
        recent_10[h].append((h_res, margin))
        recent_10[a].append((a_res, -margin))

        if is_neutral == 0:
            home_venue_8[h].append(h_res)
            away_venue_8[a].append(a_res)

        h2h_5[pair_key].append(h_res if h == pair_key[0] else a_res)

        season_stats[h][0] += h_res
        season_stats[h][1] += margin
        season_stats[h][2] += 1
        season_stats[a][0] += a_res
        season_stats[a][1] -= margin
        season_stats[a][2] += 1

        if h_res == 1.0:
            streak[h] = streak[h] + 1 if streak[h] > 0 else 1
            streak[a] = streak[a] - 1 if streak[a] < 0 else -1
        elif a_res == 1.0:
            streak[a] = streak[a] + 1 if streak[a] > 0 else 1
            streak[h] = streak[h] - 1 if streak[h] < 0 else -1
        else:
            streak[h] = 0
            streak[a] = 0

        last_date[h] = gdate
        last_date[a] = gdate

    for col, arr in feat_arrays.items():
        df[col] = arr

    df["off_def_edge_5"] = (df["home_pts_for_5"] - df["away_pts_against_5"]) - (
        df["away_pts_for_5"] - df["home_pts_against_5"]
    )
    df["market_elo_diff"] = df["market_implied_prob"] - df["elo_home_win_prob"]

    # Excloem empats (0,64%) per fer classificació binària neta
    df = df[df["score_home"] != df["score_away"]].copy().reset_index(drop=True)
    df["home_win"] = (df["score_home"] > df["score_away"]).astype(int)

    # Renombrem marcadors perquè mai entrin com a predictors (només per revisar errors al final)
    df = df.rename(columns={"score_home": "_meta_score_home", "score_away": "_meta_score_away"})
    return df


def get_temporal_train_test(df, cutoff_season=2020):
    train_df = df[df["schedule_season"] <= cutoff_season].copy().reset_index(drop=True)
    test_df = df[df["schedule_season"] > cutoff_season].copy().reset_index(drop=True)
    return train_df, test_df


def get_expanding_season_cv(train_df, val_windows=None):
    if val_windows is None:
        val_windows = [
            (2001, 2004),
            (2005, 2008),
            (2009, 2012),
            (2013, 2016),
            (2017, 2020),
        ]

    seasons = train_df["schedule_season"].values
    splits = []
    for val_start, val_end in val_windows:
        train_idx = np.where(seasons < val_start)[0]
        val_idx = np.where((seasons >= val_start) & (seasons <= val_end))[0]
        splits.append((train_idx, val_idx))
    return splits
