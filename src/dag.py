from src import config


def get_dag_edges():
    return [
        ("demand", "pricing"),
        ("demand", config.TARGET_COL),
        ("competitor_price", "pricing"),
        ("competitor_price", config.TARGET_COL),
        ("pricing", config.TARGET_COL),
    ]


def get_confounders():
    return list(config.CONFOUNDERS)
