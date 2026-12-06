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
