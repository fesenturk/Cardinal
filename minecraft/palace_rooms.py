"""A furnished lower floor for the private copy of Builtmore Mansion, in source coordinates."""

ROOMS = (
    "dining",
    "lounge",
    "music",
    "cinema",
    "billiards",
    "library",
    "suite",
    "dressing",
    "kitchen",
    "conservatory",
    "spa",
    "studio",
)
CARPETS = (
    "red",
    "brown",
    "blue",
    "red",
    "green",
    "cyan",
    "purple",
    "pink",
    "yellow",
    "lime",
    "light_blue",
    "orange",
)


def furnish():
    edits = {}
    destinations = {}
    fixtures = {}

    def put(x, y, z, name, **properties):
        edits[(x, y, z)] = (name, tuple(sorted(properties.items())))

    def fill(x1, y1, z1, x2, y2, z2, name, **properties):
        for x in range(x1, x2 + 1):
            for z in range(z1, z2 + 1):
                for y in range(y1, y2 + 1):
                    put(x, y, z, name, **properties)

    # One continuous undercroft, underneath the original ground floor.
    fill(1, -7, 1, 138, -2, 55, "air")
    fill(0, -8, 0, 139, -8, 56, "polished_andesite")
    for z in (0, 25, 31, 56):
        fill(0, -7, z, 139, -2, z, "smooth_sandstone")
    for x in (0, 23, 46, 69, 92, 115, 139):
        for a, b in ((0, 25), (31, 56)):
            fill(x, -7, a, x, -2, b, "smooth_sandstone")
    for x in range(2, 139, 6):
        for z in (3, 21, 28, 35, 53):
            put(x, -2, z, "sea_lantern")
    fill(1, -8, 26, 138, -8, 30, "quartz_bricks")
    for i, name in enumerate(ROOMS):
        a = 1 + 23 * (i % 6)
        b = 1 if i < 6 else 32

        # Local y=0 is the walk surface. Each room opens into the common gallery.
        def p(x, y, z, block, **state):
            put(a + x, -7 + y, b + z, block, **state)

        def f(x1, y1, z1, x2, y2, z2, block, **state):
            fill(a + x1, -7 + y1, b + z1, a + x2, -7 + y2, b + z2, block, **state)

        def chair(x, z, direction="north", material="dark_oak"):
            p(
                x,
                0,
                z,
                material + "_stairs",
                facing=direction,
                half="bottom",
                shape="straight",
                waterlogged="false",
            )

        def table(x, z, w, l):
            f(
                x,
                1,
                z,
                x + w - 1,
                1,
                z + l - 1,
                "dark_oak_slab",
                type="bottom",
                waterlogged="false",
            )
            for tx in {x, x + w - 1}:
                for tz in {z, z + l - 1}:
                    p(tx, 0, tz, "oak_fence")

        def plant(x, z):
            p(x, 0, z, "potted_azalea_bush")

        def couch(x, z, w, direction="north"):
            for d in range(w):
                chair(x + d, z, direction, "spruce")

        door = 25 if i < 6 else 31
        fill(a + 9, -7, door, a + 12, -4, door, "air")
        f(1, -1, 1, 20, -1, 22, "dark_oak_planks")
        f(5, 0, 6, 16, 0, 16, CARPETS[i] + "_carpet")
        for cx, cz in ((2, 2), (19, 2), (2, 20), (19, 20)):
            p(cx, 0, cz, "chiseled_quartz_block")
            p(cx, 1, cz, "lantern", hanging="false")
        for cx in range(4, 19, 4):
            p(cx, 4, 2, "sea_lantern")
            p(cx, 4, 20, "sea_lantern")
        destinations[name] = (a + 10, -7, b + (20 if i < 6 else 3))
        if name == "dining":
            table(8, 5, 5, 12)
            for z in range(5, 17, 2):
                chair(7, z, "east")
                chair(13, z, "west")
            p(10, 2, 8, "cake", bites="0")
            p(10, 2, 13, "candle", candles="3", lit="true")
            fixtures[name] = (a + 10, -5, b + 8)
        elif name == "lounge":
            couch(5, 6, 6)
            couch(5, 13, 6, "south")
            table(6, 9, 4, 2)
            f(15, 0, 5, 18, 2, 6, "polished_blackstone_bricks")
            p(16, 1, 5, "shroomlight")
            p(17, 1, 5, "shroomlight")
            plant(4, 16)
            plant(14, 16)
            fixtures[name] = (a + 16, -6, b + 5)
        elif name == "music":
            f(5, 0, 5, 11, 0, 9, "black_concrete")
            f(5, 1, 5, 11, 1, 8, "black_concrete")
            f(5, 1, 9, 11, 1, 9, "quartz_slab", type="bottom")
            p(5, 0, 9, "note_block")
            p(16, 0, 6, "jukebox")
            chair(8, 11)
            couch(12, 15, 5)
            fixtures[name] = (a + 16, -7, b + 6)
        elif name == "cinema":
            f(4, 1, 2, 17, 4, 2, "white_concrete")
            f(3, 0, 2, 18, 0, 2, "black_concrete")
            for z in (7, 11, 15):
                for x in (5, 9, 13):
                    couch(x, z, 3)
            fixtures[name] = (a + 7, -5, b + 2)
        elif name == "billiards":
            for z in (5, 13):
                f(6, 0, z, 14, 0, z + 3, "dark_oak_planks")
                f(7, 1, z, 13, 1, z + 3, "green_carpet")
                p(7, 1, z, "white_carpet")
                p(13, 1, z + 3, "red_carpet")
            chair(17, 10, "west")
            fixtures[name] = (a + 9, -6, b + 5)
        elif name == "library":
            for x in (2, 7, 15, 19):
                f(x, 0, 4, x, 3, 13, "bookshelf")
            table(8, 16, 4, 2)
            chair(9, 18)
            p(13, 0, 16, "lectern", facing="south")
            fixtures[name] = (a + 13, -7, b + 16)
        elif name == "suite":
            for x in (8, 9):
                p(x, 0, 7, "blue_bed", facing="north", part="head", occupied="false")
                p(x, 0, 8, "blue_bed", facing="north", part="foot", occupied="false")
            for x in (6, 11):
                p(x, 0, 7, "barrel", facing="up")
                p(x, 1, 7, "lantern")
            f(15, 0, 12, 18, 2, 12, "bookshelf")
            couch(5, 16, 4)
            table(13, 5, 4, 2)
            chair(15, 7)
            fixtures[name] = (a + 8, -7, b + 7)
        elif name == "dressing":
            for x in (3, 4, 6, 7, 15, 16, 18, 19):
                f(x, 0, 5, x, 2, 6, "barrel", facing="south")
            f(7, 1, 16, 13, 3, 16, "light_blue_stained_glass")
            table(7, 14, 7, 1)
            chair(10, 12, "south")
            fixtures[name] = (a + 9, -5, b + 16)
        elif name == "kitchen":
            f(2, 0, 4, 19, 0, 5, "polished_andesite")
            f(2, 0, 6, 3, 0, 16, "smooth_quartz")
            for x in (5, 7, 9):
                p(x, 0, 5, "smoker", facing="south")
                p(x + 1, 0, 5, "furnace", facing="south")
            p(16, 0, 5, "water_cauldron", level="3")
            table(7, 11, 8, 3)
            p(9, 2, 12, "cake", bites="0")
            fixtures[name] = (a + 5, -7, b + 5)
        elif name == "conservatory":
            for x, z in ((4, 4), (16, 4), (4, 15), (16, 15)):
                f(x, 0, z, x + 2, 0, z + 2, "moss_block")
                p(x + 1, 1, z + 1, "flowering_azalea")
                p(x, 1, z, "fern")
            table(8, 9, 4, 3)
            chair(7, 10, "east")
            chair(12, 10, "west")
            fixtures[name] = (a + 5, -6, b + 5)
        elif name == "spa":
            f(3, 0, 6, 9, 0, 12, "prismarine_bricks")
            f(4, 0, 7, 8, 0, 11, "water", level="0")
            f(12, 0, 6, 17, 0, 12, "smooth_quartz")
            f(13, 0, 7, 16, 0, 11, "water", level="0")
            couch(7, 16, 6)
            p(17, 0, 17, "water_cauldron", level="3")
            fixtures[name] = (a + 17, -7, b + 17)
        elif name == "studio":
            for x in (4, 11, 17):
                p(x, 0, 6, "oak_fence")
                p(x, 1, 6, "white_concrete")
                p(x, 2, 6, "orange_terracotta")
            table(6, 12, 8, 2)
            p(6, 0, 16, "crafting_table")
            p(16, 0, 9, "loom", facing="west")
            chair(9, 15)
            fixtures[name] = (a + 16, -7, b + 9)
    # The new flight opens off the existing east ground-floor gallery.
    for i in range(8):
        x = 124 + i
        surface = -7 + i
        fill(x, surface, 27, x, min(3, surface + 4), 29, "air")
        fill(x, -8, 27, x, surface - 1, 29, "quartz_bricks")
        if i < 7:
            fill(
                x,
                surface - 1,
                27,
                x,
                surface - 1,
                29,
                "quartz_stairs",
                facing="east",
                half="bottom",
                shape="straight",
                waterlogged="false",
            )
    return edits, destinations, fixtures
