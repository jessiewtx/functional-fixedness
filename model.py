from gridworld import (
    TRAINING, TRANSFER, WALL, GREEN_FAR, RIGHT, parse, jump, bfs, at, at_facing
)


# estimate expeced num of steps from jump to goal, made with AI help
# called "theta" later on
def posterior(prior_mean, prior_var, ys, obs_var = 1.0):
    """
    Conjugate Gaussian update, in precision form.

    theta ~ N(prior_mean, prior_var), and each demonstration gives
    an observation y ~ N(theta, obs_var).

    prior_mean = initial guess for expected steps
    prior_var = uncertainty
    ys = observed costs (list)
    obs_var = assumed variance of obs
    """

    precision = 1.0 / prior_var + len(ys) / obs_var

    mean = (prior_mean / prior_var + sum(ys) / obs_var) / precision

    return mean, 1.0 / precision


# def plan(direct, to_green, theta):
#     """
#     Compare two routes, return (choice, predicted cost)

#     direct = shortest distance walking from start to goal
#     to_green = shortest walking distance from start to green tile
#     theta = estimated walking cost from jump to goal (see fcn above)
#     """

#     use_green = to_green + 1 + theta

#     if use_green < direct:

#         return "green", use_green

#     return "direct", float(direct)


STATES = ['S', 'G', 'L', 'X']

ACTIONS = {

    'S': ["walk-to-goal", "walk-to-green"],
    'G': ["jump"],
    'L': ["walk-to-goal"],
    'X': [],

}

TRANSITIONS = {

    ('S', "walk-to-green"): 'G',
    ('S', "walk-to-goal"):  'X',
    ('G', "jump"):          'L',
    ('L', "walk-to-goal"):  'X',


}


def abstract_cost(state, action, cost, theta):
    """
    One transition step
    """

    if (state, action) == ("S", "walk-to-green"):

        return cost["to_green"]

    if (state, action) == ("S", "walk-to-goal"):

        return cost["direct"]

    if (state, action) == ("G", "jump"):

        return 1

    if (state, action) == ("L", "walk-to-goal"):

        return theta

    raise ValueError(f"no cost exists")


def abstract_plan(cost, theta, state="S"):
    """
    Find cheapest path from a state to X
    returns (total_cost, [actions])
    """

    if state == "X":
        return 0.0, []

    best = None

    for action in ACTIONS[state]:

        next = TRANSITIONS[(state, action)]

        step = abstract_cost(state, action, cost, theta)

        rest_cost, rest_actions = abstract_plan(cost, theta, next)

        total = step + rest_cost

        if best is None or total < best[0]:

            best = (total, [action] + rest_actions)

    return best


def measure(rows):
    """
    Measure costs, find actual num steps for route
    """

    tiles, start, goal, green = parse(rows) # from gridworld, tiles is grid

    start_state = (start[0], start[1], RIGHT)

    direct, _ = bfs(tiles, start_state, at(goal)) # path is not needed

    to_green, green_path = bfs(tiles, start_state, at_facing(green, RIGHT))

    landing = jump(tiles, (green[0], green[1], RIGHT))

    to_goal, goal_path = bfs(tiles, landing, at(goal)) # starts at landing loc

    return {
        "direct": direct,
        "to_green": to_green,
        "to_goal": to_goal,
        "use_green": to_green + 1 + to_goal,
        "moves": green_path + ["JUMP"] + goal_path,
    }

# agent learns, written w AI
def execute_plan(cost, actions, mean, var):

    state = "S"
    total = 0

    for action in actions:

        next_state = TRANSITIONS[(state, action)]

        if state == "L" and next_state == "X":

            # Observe actual cost after jumping
            actual = cost["to_goal"]

            # Update belief after reaching goal
            mean, var = posterior(mean, var, [actual])

        else:

            actual = abstract_cost(state, action, cost, mean)

        total += actual
        state = next_state

    return total, mean, var


def bamdp_episode(cost, mean, var):

    # Plan based on current belief
    predicted, actions = abstract_plan(cost, mean)

    # Execute and update belief
    actual, mean, var = execute_plan(
        cost, actions, mean, var
    )

    return predicted, actual, actions, mean, var


if __name__ == "__main__":

    # testcases for inference, made by AI
    train = measure(TRAINING)
    test = measure(TRANSFER)

    ys = [train["to_goal"]] * 4
    theta, theta_var = posterior(4.0, 1.0, ys)
    print(f"after 4 demos of y={train['to_goal']}: "
          f"theta ~ N({theta:.2f}, {theta_var:.2f})\n")

    def route_name(actions):
        return "green" if "jump" in actions else "direct"

    runs = [
        ("abstract + learned theta", abstract_plan(test, theta)),
        ("abstract + true cost",     abstract_plan(test, test["to_goal"])),
        ("flat planner (BFS)",       (float(test["direct"]), ["walk-to-goal"])),
    ]

    print(f"{'model':<26}{'chooses':<10}{'predicted':>10}{'realized':>10}")
    for name, (predicted, actions) in runs:
        choice = route_name(actions)
        realized = test["direct"] if choice == "direct" else test["use_green"]
        print(f"{name:<26}{choice:<10}{predicted:>10.1f}{realized:>10}")

    names = {(1, 0): "right", (-1, 0): "left", (0, 1): "up", (0, -1): "down", "JUMP": "JUMP"}
    print("\nexecuted route on transfer level:")
    print("  " + " -> ".join(names[m] for m in test["moves"]))
    print(f"  {len(test['moves'])} actions, {test['use_green']} time steps "
        f"(direct would have been {test['direct']})")

    print("\ndemos  theta  est. via-green  chooses")
    for n in range(0, 7):
        th, _ = posterior(4.0, 1.0, [train["to_goal"]] * n)
        _, actions = abstract_plan(test, th)
        choice = "green" if "jump" in actions else "direct"
        print(f"{n:>5}  {th:>5.2f}  {test['to_green'] + 1 + th:>14.2f}  {choice}")

    print("\nRepeated transfer trials:")

    mean, var = theta, theta_var

    for trial in range(1, 7):

        print(f"\nTrial {trial}")
        print(f"Initial theta: {mean:.3f}")

        predicted, actual, actions, mean, var = bamdp_episode(
            test, mean, var
        )

        print(f"Route: {route_name(actions)}")
        print(f"Predicted cost: {predicted:.3f}")
        print(f"Actual cost: {actual}")
        print(f"Updated theta: {mean:.3f}")
        print(f"Updated variance: {var:.3f}")

    print("\nlevel comparison (theta = 2.4, learned from training)")
    print(f"{'level':<12}{'direct':>7}{'green':>7}{'believed':>10}"
          f"{'model':>8}{'habit':>8}{'optimal':>9}")
    for lname, rows in [("TRANSFER", TRANSFER), ("WALL", WALL),
                        ("GREEN_FAR", GREEN_FAR)]:
        c = measure(rows)
        believed = c["to_green"] + 1 + theta
        _, acts = abstract_plan(c, theta)
        optimal = "green" if c["use_green"] < c["direct"] else "direct"
        print(f"{lname:<12}{c['direct']:>7}{c['use_green']:>7}{believed:>10.1f}"
              f"{route_name(acts):>8}{'green':>8}{optimal:>9}")
