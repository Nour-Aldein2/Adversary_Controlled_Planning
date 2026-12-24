"""Print the room as text: '#' wall, `.` free, ⬚ watched, `s` start, g goal, σ sensor."""
function print_room(room::Room, sensors::Vector{Sensor})
    # Step 1: turn each Bool into a Char
    grid = map(w -> w ? '#' : '.', room.walls)

    # Step 1b: mark free cells seen by any sensor
    for cell in CartesianIndices(grid)
        if grid[cell] == '.' && any(s -> is_visible(room, s, cell), sensors)
            grid[cell] = '⬚'
        end
    end

    # Step 2: mark special cells (a CartesianIndex works directly as an index)
    grid[room.start] = 's'
    for g in room.goals
        grid[g] = 'g'
    end
    for s in sensors
        grid[s.position] = 'σ'
    end

    # Step 3: print one row per line
    for r in eachrow(grid)
        println(join(r, ' '))
    end
end
