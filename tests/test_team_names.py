from __future__ import annotations

from football_prediction.ingest.team_names import clubelo_slug, normalize_team_name


def test_aliases_align_understat_and_football_data() -> None:
    assert normalize_team_name("Manchester United") == normalize_team_name("Man United")
    assert normalize_team_name("Manchester City") == normalize_team_name("Man City")
    assert normalize_team_name("Wolverhampton Wanderers") == normalize_team_name("Wolves")
    assert normalize_team_name("Newcastle United") == normalize_team_name("Newcastle")
    assert normalize_team_name("Atlético Madrid") == normalize_team_name("Atletico Madrid")
    assert normalize_team_name("Athletic Club") == normalize_team_name("Ath Bilbao")
    assert normalize_team_name("Ath Madrid") == normalize_team_name("Atletico Madrid")
    assert normalize_team_name("Rayo Vallecano") == normalize_team_name("Vallecano")
    assert normalize_team_name("RB Leipzig") == normalize_team_name("RasenBallsport Leipzig")
    assert normalize_team_name("FC Cologne") == normalize_team_name("FC Koln")
    assert normalize_team_name("Borussia M.Gladbach") == normalize_team_name("M'gladbach")
    assert normalize_team_name("Eintracht Frankfurt") == normalize_team_name("Ein Frankfurt")
    assert normalize_team_name("Parma Calcio 1913") == normalize_team_name("Parma")
    assert normalize_team_name("Bayern Munich") == "bayern"
    assert normalize_team_name("Paris Saint-Germain") == "psg"


def test_clubelo_slugs() -> None:
    assert clubelo_slug("man city") == "ManCity"
    assert clubelo_slug("psg") == "ParisSG"
    assert clubelo_slug("saint-etienne") == "Saint-Etienne"
    assert clubelo_slug("espanol") == "Espanyol"
    assert clubelo_slug("leipzig") == "RBLeipzig"
    assert clubelo_slug("nurnberg") == "Nuernberg"
    assert clubelo_slug("kiel") == "Holstein"
    assert clubelo_slug("rayo") == "RayoVallecano"
    assert clubelo_slug("athletic") == "Bilbao"
    assert clubelo_slug("coventry") == "Coventry"
    assert clubelo_slug("hull") == "Hull"
    assert clubelo_slug("deportivo") == "Depor"
    assert clubelo_slug("racing") == "Santander"
    assert clubelo_slug("elversberg") == "Elversberg"
    assert clubelo_slug("paris fc") == "ParisFC"
    assert normalize_team_name("Coventry City") == "coventry"
    assert normalize_team_name("Hull City") == "hull"
    assert normalize_team_name("Racing Santander") == "racing"
    assert normalize_team_name("Deportivo La Coruna") == "deportivo"
    assert normalize_team_name("SV Elversberg") == "elversberg"
