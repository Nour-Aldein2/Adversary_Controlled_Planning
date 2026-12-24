"""
    value_iteration(room, c; tol = 1e-9, max_iter = 10_000) -> Vector{Float64}

Cost-to-go v(s): the cheapest total cost from state `s` to a goal under the
cost vector `c`. Goals have v = 0; walls and cut-off cells stay at Inf.
"""
function value_iteration(room::Room, c::AbstractVector{<:Real}; tol = 1e-9, max_iter = 10_000)
    n = length(room.walls)
    v = fill(Inf, n)
    for g in room.goals
        v[state_index(room, g)] = 0.0
    end

    for sweep in 1:max_iter
        Δ = 0.0                                  # largest change in this sweep
        order = isodd(sweep) ? (n:-1:1) : (1:n)    # alternate directions: far fewer sweeps
        for s in order
            cell = cell_of(room, s)
            if room.walls[cell] || cell in room.goals
                continue
            end

            best = Inf
            for a in eachindex(ACTIONS)
                if !is_valid_move(room, cell, ACTIONS[a])
                    continue
                end
                s′ = state_index(room, cell + ACTIONS[a])
                cost = c[sa_index(room, s, a)] + v[s′]

                if cost < best
                    best = cost
                end
            end

            if best < v[s]
                Δ = max(Δ, v[s] - best)
                v[s] = best
            end
        end
        Δ < tol && return v
    end
    @warn "value_iteration did not converge after $max_iter sweeps"
    return v
end


"""
    greedy_path(room, c, v) -> Vector{Tuple{Int,Int}}

Follow the cheapest action from the start until a goal: the (s, a) pairs of the path.
"""
function greedy_path(room::Room, c::AbstractVector{<:Real}, v::AbstractVector{<:Real})
    s = state_index(room, room.start)
    v[s] == Inf && error("No path from the start to a goal")
    path = Tuple{Int, Int}[]

    for _ in 1:length(v)                          # at most one step per state
        cell = cell_of(room, s)
        cell in room.goals && return path         # reached a goal

        best, best_a, best_s′ = Inf, 0, 0
        for a in eachindex(ACTIONS)
            is_valid_move(room, cell, ACTIONS[a]) || continue
            s′ = state_index(room, cell + ACTIONS[a])
            cost = c[sa_index(room, s, a)] + v[s′]
            if cost < best
                best, best_a, best_s′ = cost, a, s′
            end
        end

        push!(path, (s, best_a))                  # record the move …
        s = best_s′                               # … and take it
    end
    error("greedy_path did not reach a goal")
end


"""
    path_to_f(room, path) -> SparseVector{Float64}

Frequency vector of a path: 1 at every (s, a) it uses, 0 elsewhere.
"""
function path_to_f(room::Room, path::Vector{Tuple{Int, Int}})
    n   = length(room.walls) * length(ACTIONS)
    idx = [sa_index(room, s, a) for (s, a) in path]
    return sparsevec(idx, ones(length(idx)), n)
end


"""
    best_response(room, c) -> SparseVector{Float64}

Row oracle R(c) = f (paper, Sec. 4.1): the robot's cheapest path under `c`.
"""
function best_response(room::Room, c::AbstractVector{<:Real})
    v    = value_iteration(room, c)
    path = greedy_path(room, c, v)
    return path_to_f(room, path)
end
