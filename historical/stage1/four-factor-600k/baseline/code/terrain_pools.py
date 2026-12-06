import random


PILOT_BOUNDS = ((-5, 5), (.15, .60))
BAND_BOUNDS = ((5, 7), (.15, .45))


def levels(count, seed, bounds=PILOT_BOUNDS):
    generator = random.Random(seed)
    columns = []
    for lower, upper in bounds:
        values = [round(lower + (upper - lower) * (index + generator.random()) / count, 7) for index in range(count)]
        generator.shuffle(values)
        columns.append(values)
    return [dict(id=index, values=[slope, friction, 1, 1, 1, 1, 1])
            for index, (slope, friction) in enumerate(zip(*columns))]


def train_asset(band=False):
    fields = ['slope_degrees', 'ground_friction', 'walker_damper_scale', 'walker_left_arm_mass',
              'walker_right_arm_mass', 'walker_left_leg_mass', 'walker_right_leg_mass']
    seed = 462301 if band else 462201
    return dict(version=1, seed=seed, fields=fields, levels=levels(64, seed, BAND_BOUNDS if band else PILOT_BOUNDS))


def left_leg_asset():
    asset = train_asset(True)
    asset['mass_seed'] = 462801
    rng = random.Random(asset['mass_seed'])
    count = len(asset['levels'])
    masses = [round(.8 + .4 * (i + rng.random()) / count, 7) for i in range(count)]
    rng.shuffle(masses)
    for level, mass in zip(asset['levels'], masses):
        level['values'][5] = mass
    return asset


def bilateral_asset():
    asset = left_leg_asset()
    asset['right_mass_seed'] = 462902
    rng = random.Random(asset['right_mass_seed'])
    # Balance all four light/heavy pairs while stratifying the right marginal.
    halves = [[round(.8 + .4 * (i + rng.random()) / 64, 7) for i in range(j, j + 32)]
              for j in (0, 32)]
    for half in halves:
        rng.shuffle(half)
    for side in range(2):
        right = halves[0][side*16:(side+1)*16] + halves[1][side*16:(side+1)*16]
        rng.shuffle(right)
        levels = [level for level in asset['levels'] if (level['values'][5] >= 1) == bool(side)]
        for level, mass in zip(levels, right):
            level['values'][6] = mass
    return asset
