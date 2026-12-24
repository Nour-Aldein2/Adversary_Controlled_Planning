# Paper, Sec. 4, eq. (4):  max v·s  s.t.  Ev + Cq ≥ 0,  1·q = 1,  q ≥ 0
# "q gives the optimal mixture of costs for the adversary"
# https://ergo-code.github.io/HiGHS/dev/interfaces/julia/


"""
    direct_lp(room, adv) -> (value, q, v)

Solve the whole game in one LP (paper, eq. 4): the game's value, the
adversary's optimal mixed strategy `q`, and the robot's cost-to-go `v`.
"""
function direct_lp(room::Room, adv::Adversary)
    n = length(room.walls)                      # number of states
    k = size(adv.O, 2)                          # Number of sensors
    start = state_index(room, room.start)
    goals = [state_index(room, g) for g in room.goals]

    # 1. The model, using  HiGHS as the solver
    model = Model(HiGHS.Optimizer)
    set_silent(model)                         # no solver log
    Ot     = sparse(adv.O')                           # column i of Ot = row i of O
    rv, nz = rowvals(Ot), nonzeros(Ot)

    # 2. Variables
    @variable(model, v[1:n])                    # cost-to-go of every state
    @variable(model, q[1:k] >= 0)               # adversary's mixed strategy

    # 3. Constraints
    @constraint(model, sum(q) == 1)             # 1.q = 1
    for g in goals
        @constraint(model, v[g] == 0)           # goals cost nothing
    end
    for s in 1:n                                # one row of Ev + Cq ≥ 0 per valid (s, a)
        cell = cell_of(room, s)
        (room.walls[cell] || s in goals) && continue
        for a in eachindex(ACTIONS)
            is_valid_move(room, cell, ACTIONS[a]) || continue
            s′ = state_index(room, cell + ACTIONS[a])
            i = sa_index(room, s, a)
            obs = AffExpr(0.0)                        # Σⱼ O[i, j] q[j], non-zeros only
            for t in nzrange(Ot, i)
                add_to_expression!(obs, nz[t], q[rv[t]])
            end
            @constraint(model, v[s] <= adv.m[i] + obs + v[s′])
        end
    end
     
    # 4. Objective: the start's cost-to-go, as large as the adversary can make i
    @objective(model, Max, v[start])

    # 5. Solve, then read the answers
    optimize!(model)
    @assert is_solved_and_feasible(model)
    return objective_value(model), value.(q), value.(v)


end