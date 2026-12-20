execute unless entity @s[type=minecraft:player] run return 0
execute if entity @e[tag=cardinal_player_body,limit=1] run return run minecraft:teleport @e[tag=cardinal_player_body,limit=1] @s
tellraw @s {"text":"Cardinal's body is unavailable. Try again after respawn."}
