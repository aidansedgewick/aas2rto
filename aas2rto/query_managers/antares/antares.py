from pathlib import Path

try:
    import antares_client
except:
    antares_client = None

if antares_client is not None:
    from antares_client import StreamingClient

from aas2rto.query_managers.base import LightcurveQueryManager, KafkaQueryManager
from aas2rto.target_lookup import TargetLookup


class AntaresQueryManager:


    def __init__(self, config: dict, target_lookup: TargetLookup)