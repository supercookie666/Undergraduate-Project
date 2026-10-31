from .fedavg import aggregate as fedavg
from .fedavgm import aggregate as fedavgm
from .fedprox import aggregate as fedprox
from .fedawa import aggregate as fedawa
from .fedhla import aggregate as fedhla
from .fednova import aggregate as fednova
from .scaffold import aggregate as scaffold
from .fedbn import aggregate as fedbn

AGGREGATORS = {
    "fedavg": fedavg,
    "avg": fedavg,
    "fedavgm": fedavgm,
    "avgm": fedavgm,
    "fedprox": fedprox,
    "prox": fedprox,
    "proxy": fedprox,
    "fedawa": fedawa,
    "awa": fedawa,
    "fedhla": fedhla,
    "hla": fedhla,
    "fedyoga": fedhla,
    "fednova": fednova,
    "nova": fednova,
    "scaffold": scaffold,
    "fedbn": fedbn,
}
