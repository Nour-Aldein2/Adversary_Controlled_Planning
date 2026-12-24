function move_cost(action::CartesianIndex{2})
    x, y = Tuple(action)
    r = hypot(x, y)
    return r
end

"""
    sa_index(room, s, a) -> Int

Position of the state-action pair (state number `s`, action number `a`)
in a cost vector `c` or frequency vector `f`.
"""
function sa_index(room::Room, s::Int, a::Int)
    return (s - 1) * length(ACTIONS) + a
end
sa_index(room::Room, cell::CartesianIndex{2}, action::CartesianIndex{2}) =
    sa_index(room, state_index(room, cell), findfirst(==(action), ACTIONS))


""" Adds the time step cost to the length of the path (as penalty)"""
function get_move_cost_vector(room::Room)
    cost_vector = zeros(length(room.walls) * length(ACTIONS))   # one entry per (s, a)
    for s in 1:length(room.walls)
        for a in 1:length(ACTIONS)
            i = sa_index(room, s, a)
            cost_vector[i] = TIME_STEP_COST + move_cost(ACTIONS[a])
        end
    end
    return cost_vector
end


# function cost_vector(room::Room, sensor::Sensor)
#     cost_vector = spzeros(length(room.walls) * length(ACTIONS))
#     for s in 1:length(room.walls)
#         for a in 1:length(ACTIONS)
#             if !is_valid_move(room, cell_of(room, s), ACTIONS[a])
#                 continue
#             end
#             s′ = cell_of(room, s) + ACTIONS[a]      # the cell the robot moves into
#             i = sa_index(room, s, a)
#             cost_vector[i] = getting_observed_cost(room, sensor, s′)
#         end
#     end
#     return cost_vector
# end


function cost_vector(room::Room, sensor::Sensor)
    n = length(room.walls) * length(ACTIONS)
    R = sensor.range
    lo = max(sensor.position - CartesianIndex(R, R), CartesianIndex(1, 1))
    hi = min(sensor.position + CartesianIndex(R, R), CartesianIndex(size(room.walls)))
    idx, vals = Int[], Float64[]
    for cell in lo:hi                                  # only cells the sensor could see
        room.walls[cell] && continue
        cost = getting_observed_cost(room, sensor, cell)
        cost == 0 && continue
        for a in eachindex(ACTIONS)                    # every move that enters this cell
            from = cell - ACTIONS[a]
            checkbounds(Bool, room.walls, from) || continue
            room.walls[from] && continue
            is_valid_move(room, from, ACTIONS[a]) || continue
            push!(idx, sa_index(room, state_index(room, from), a))
            push!(vals, cost)
        end
    end
    return sparsevec(idx, vals, n)
end

