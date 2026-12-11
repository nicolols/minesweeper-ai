from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from math import comb
import numpy as np
from minesweeper_ai.agents.rules_agent import RulesAgent
from ..core import BoardConfig, Move, Observation, neighbors

class CSPAgent(RulesAgent):
    """
    Agent 3: exact frontier enumeration + global mine-count weighting
    """
    name = "csp"

    def __init__(self, use_global_count: bool = True):
        self.use_global_count = use_global_count
        self.global_mines = None

    def reset(self, config: BoardConfig, rng: np.random.Generator):
        super().reset(config, rng)
        if self.use_global_count:
            self.global_mines = self.config.n_mines

    def act(self, obs: Observation) -> Move:
        while True:
            # Run cheap deterministic rules from Agent 1
            self._deduce(obs)

            # Update internal knowledge
            self._update_knowledge(obs)

            # If we found a guaranteed safe cell, reveal it
            if self.known_safe:
                cell = next(iter(self.known_safe))
                return Move(cell)

            # Otherwise, if there is no deterministic safe move, run CSP enumeration
            # Get probability of each cell being a mine
            probabilities = self._solve_csp(obs)

            # Update known mines and safe cells
            new_safe, new_mines = self._make_deductions(probabilities)

            # If no new knowledge is gained, we must make a guess
            if not new_mines and not new_safe:
                break

            self.known_safe.update(new_safe)
            self.known_mines.update(new_mines)

            # If we found a guaranteed safe cell, reveal it
            if self.known_safe:
                cell = next(iter(self.known_safe))
                return Move(cell)
        
        # Otherwise select lowest-risk cell
        safest_cell, risk = min(
            ((k, v) for k, v in probabilities.items() if v is not None),
            key=lambda x: x[1],
            default=None,
        )

        return Move(cell=safest_cell, is_guess=True, risk=risk)

    def _solve_csp(self, obs: Observation) -> dict[tuple[int, int], float]:
        hidden = obs.hidden_cells()
        unknown = set(hidden) - self.known_safe - self.known_mines

        # Generate frontier, interior, and constraints
        frontier = self._get_frontier(obs) & unknown
        interior = unknown - frontier
        constraints = self._get_constraints(obs)

        # Find components
        graph = self._build_graph(frontier, constraints)
        components = self._find_components(graph)

        # Enumerate each component
        component_constraints = self._get_component_constraints(components, constraints)
        remaining_mines = self.global_mines - len(self.known_mines)
        distributions = []

        for component, constaints_for_component in zip(components, component_constraints):
            result = self._enumerate_component(component, constaints_for_component, remaining_mines)
            distributions.append(result)

        # Combine component distributions
        dp = self._combine_components(distributions)

        # Probability calculation
        num_interior = len(interior)
        Z = self._total_configurations(dp, num_interior, remaining_mines)

        # For each cell
        probabilities = self._calculate_probabilities(distributions, dp, Z, remaining_mines, interior)

        return probabilities

    def _get_frontier(self, obs: Observation) -> set:
        """
        Returns the frontier of an observation.
        The frontier is the set of hidden cells adjacent to a revealed number.
        """

        rows = obs.rows
        cols = obs.cols
        frontier = set()
        
        for cell in self._clue_cells(obs):
            for neighbor in neighbors(cell, rows, cols):
                if not obs.is_revealed(neighbor):
                    frontier.add(neighbor)

        return frontier

    def _get_constraints(self, obs: Observation) -> list[Constraint]:
        """
        Returns a list of constraints obtained from the given observation.
        Known mines and known safe cells are not included in constraints.
        """

        constraints = []

        rows = obs.rows
        cols = obs.cols

        for cell in self._clue_cells(obs):
            r, c = cell
            hidden_neighbors = set()
            known_mine_count = 0

            for neighbor in neighbors(cell, rows, cols):
                if not obs.is_revealed(neighbor):
                    if neighbor in self.known_mines:
                        known_mine_count += 1
                    elif neighbor in self.known_safe:
                        continue
                    else:
                        hidden_neighbors.add(neighbor)

            remaining_mines = obs.grid[r, c] - known_mine_count

            if hidden_neighbors:
                if not 0 <= remaining_mines <= len(hidden_neighbors):
                    raise ValueError(
                        f"Inconsistent constraint at {(r, c)}: "
                        f"{remaining_mines} mines among {len(hidden_neighbors)} cells. "
                        f"Known mines: {self.known_mines}"
                    )
                
                constraints.append(Constraint(cells=hidden_neighbors, mines=remaining_mines))
            elif remaining_mines != 0:
                raise ValueError(
                    f"Inconsistent fully resolved clue at {(r, c)}: "
                    f"{remaining_mines} mines remaining"
                )

        return constraints

    @staticmethod
    def _build_graph(frontier: set, constraints: list[Constraint]) -> dict[tuple, set]:
        """
        Adjacency graph. Each frontier cell is a node. 
        Two nodes are connected if they appear in the same constraint.
        """
        
        graph = {cell: set() for cell in frontier}

        for constraint in constraints:
            cells = list(constraint.cells)

            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    c1 = cells[i]
                    c2 = cells[j]

                    graph[c1].add(c2)
                    graph[c2].add(c1)

        return graph

    @staticmethod
    def _find_components(graph: dict[tuple, set]) -> list[set]:
        """
        Returns a list of connected components from a graph.
        """
        
        components = []
        visited = set()

        for cell in graph:
            if cell in visited:
                continue

            stack = [cell]
            component = set()

            while stack:
                curr = stack.pop()

                if curr in visited:
                    continue

                component.add(curr)
                stack.extend(graph[curr])
                visited.add(curr)

            components.append(component)

        return components

    @staticmethod
    def _get_component_constraints(components: list[set], constraints: list[Constraint]) -> list[list[Constraint]]:
        """
        Returns a list where each element is a list of constraints
        corresponding to the component at that index in components.
        """
        
        result = []

        for component in components:
            component_constraints = [
                constraint
                for constraint in constraints
                if constraint.cells.issubset(component)
            ]

            result.append(component_constraints)

        return result

    @staticmethod
    def _enumerate_component(component: set, constraints: list[Constraint], max_mines: int | None = None) -> ComponentResult:
        """
        Finds valid assignments of mines to cells satisfying all constraints using backtracking.

        Returns a ComponentResult where
            total_solutions: the number of valid assignments
            mine_counts: a map containing the number of valid assignments with k mines where each cell is a mine
            solutions_by_mines: a map containing the number of valid assignments with exactly k mines
        """

        # Remove duplicate constraints
        unique = {}
        for constraint in constraints:
            unique[(frozenset(constraint.cells), constraint.mines)] = constraint
        constraints = list(unique.values())

        # Map cell to constraint indices
        cell_constraints = {cell: [] for cell in component}
        for constraint_index, constraint in enumerate(constraints):
            for cell in constraint.cells:
                cell_constraints[cell].append(constraint_index)

        # Order cells so each next cell shares a constraint with an earlier one
        # (BFS, most-constrained seed first). Constraints complete early
        # and prune the search tree sooner than an arbitrary order.
        cells = []
        seen = set()
        for seed in sorted(component, key=lambda c: -len(cell_constraints[c])):
            if seed in seen:
                continue
            seen.add(seed)
            queue = [seed]
            queue_index = 0
            while queue_index < len(queue):
                cur = queue[queue_index]; queue_index += 1
                cells.append(cur)
                next = set()
                for constraint_index in cell_constraints[cur]:
                    next.update(constraints[constraint_index].cells)
                for neighbor in sorted(next - seen, key=lambda c: -len(cell_constraints[c])):
                    seen.add(neighbor)
                    queue.append(neighbor)

        n = len(cells)
        cell_cons = [cell_constraints[cell] for cell in cells]
        targets = [constraint.mines for constraint in constraints]
        assigned_mines = [0] * len(constraints)
        unassigned = [len(constraint.cells) for constraint in constraints]
        assignment = [0] * n

        # Result for backtracking
        total_solutions = 0
        solutions_by_mines = defaultdict(int)
        mine_counts = [defaultdict(int) for _ in range(n)]

        def backtrack(index: int, mines_so_far: int):
            nonlocal total_solutions

            # If global mine count is known and the number of assigned mines
            # exceeds the global maximum number of unassigned mines,
            # then we brune this branch
            if max_mines is not None and mines_so_far > max_mines:
                return

            # If all cells are assigned, check if all constraints are satisfied
            if index == n:
                # If the assignment satisfies all the constraints on this component
                # We have found one more valid assignment
                total_solutions += 1

                # We have found one more assignment using k mines
                k = mines_so_far
                solutions_by_mines[k] += 1
                for i in range(n):
                    # We have found one more assignment with k mines where cell is a mine
                    if assignment[i]:
                        mine_counts[i][k] += 1
                return

            # Continue with branching
            touching = cell_cons[index]

            # Two possible choices: this cell is not a mine or this cell is a mine
            for value in (0, 1):
                ok = True
                for constraint_index in touching:
                    unassigned[constraint_index] -= 1
                    assigned_mines[constraint_index] += value

                # Only constraints containing this cell can have changed
                for constraint_index in touching:
                    target = targets[constraint_index]
                    mines = assigned_mines[constraint_index]
                    remaining = unassigned[constraint_index]

                    # If too many mines are assigned, this assignment is not valid
                    if mines > target:
                        ok = False
                        break

                    # If there are not enough unassigned cells to reach the target 
                    # specified by the constraint, this assignment is not valid
                    if mines + remaining < target:
                        ok = False
                        break

                if ok:
                    assignment[index] = value
                    backtrack(index + 1, mines_so_far + value)
                    assignment[index] = 0

                # Undo choice
                for constraint_index in touching:
                    unassigned[constraint_index] += 1
                    assigned_mines[constraint_index] -= value
        
        # Start backtracking
        backtrack(0, 0)

        return ComponentResult(
            total_solutions=total_solutions,
            solutions_by_mines=dict(solutions_by_mines),
            mine_counts={
                cells[i]: dict(mine_counts[i]) for i in range(n)
            }
        )

    @staticmethod
    def _combine_components(component_distributions: list[ComponentResult]) -> dict[int, int]:
        """
        Count the number of ways to assign i components such that
        they contain k mines using dynamic programming.
        """
        
        dp = {0: 1}

        for distribution in component_distributions:
            new_dp = {}

            for existing_mines, existing_ways in dp.items():
                for component_mines, component_ways in distribution.solutions_by_mines.items():
                    total_mines = existing_mines + component_mines

                    new_dp[total_mines] = (
                        new_dp.get(total_mines, 0)
                        + existing_ways * component_ways
                    )

            dp = new_dp

        return dp

    @staticmethod
    def _total_configurations(dp: dict[int, int], interior_count: int, remaining_mines: int):
        """
        Returns the total number of valid board configurations with exactly
        the given number of remaining mines.
        
        Summation of k mines of dp[k] * U choose (M-k)
        where U is the number of interior cells
        and M is the total global mine count.
        """
        
        total = 0

        for frontier_mines, ways in dp.items():
            interior_mines = remaining_mines - frontier_mines

            if 0 <= interior_mines <= interior_count:
                total += ways * comb(
                    interior_count,
                    interior_mines
                )

        return total

    @staticmethod
    def _calculate_probabilities(distributions: list[ComponentResult], dp, Z: int, M: int, interior: set) -> dict[tuple[int, int], float]:
        """
        Calculates the probabilities of frontier and interior cells being mines.

        P(x_i is a mine) = number of globally valid configurations where x_i is a mine / total number of valid configurations
        P(interior mine) = expected number of interior mines / number of interior cells
        """
        
        probabilities = {}

        if Z <= 0:
            raise ValueError("Total configurations Z must be positive")

        U = len(interior)

        # Calculate probabilities for frontier cells
        for i, result in enumerate(distributions):
            other_distributions = [other for j, other in enumerate(distributions) if j != i]
            other_dp = CSPAgent._combine_components(other_distributions)

            # Calculate probability for each cell in component i
            for cell, cell_mine_counts in result.mine_counts.items():
                numerator = 0

                # k = mines in this cell's own component
                for k, cell_ways in cell_mine_counts.items():
                    # j = mines in all the other components
                    for j, other_ways in other_dp.items():
                        # Mines remaining for interior cells
                        interior_mines = M - k - j

                        if 0 <= interior_mines <= U:
                            interior_ways = comb(U, interior_mines)
                            numerator += cell_ways * other_ways * interior_ways

                probabilities[cell] = numerator / Z

        # Calculate probabilities for interior cells
        if U > 0:
            exp_interior_mines_numerator = 0

            for k, ways in dp.items():
                interior_mines = M - k

                if 0 <= interior_mines <= U:
                    exp_interior_mines_numerator += ways * comb(U, interior_mines) * interior_mines

            exp_interior_mines = exp_interior_mines_numerator / Z
            interior_prob = exp_interior_mines / U

            for cell in interior:
                probabilities[cell] = interior_prob

        return probabilities

    @staticmethod
    def _make_deductions(probabilities: dict[tuple[int, int], float]) -> tuple[set, set]:
        """
        Updates internal knowledge based on the given probabilities of cells being mines.
        """

        new_safe = set()
        new_mines = set()
        
        for cell, p in probabilities.items():
            if p == 0:
                new_safe.add(cell)
            if p == 1:
                new_mines.add(cell)

        return new_safe, new_mines

    def _update_knowledge(self, obs: Observation):
        # Remove cells that have been revealed
        self.known_safe.intersection_update(set(obs.hidden_cells()))

        # Known mines should remain hidden until the game ends
        # If a known mine is revealed, something is inconsistent

@dataclass
class Constraint:
    """
    A constraint consists of a set of hidden neighboring cells
    and the number of mines that exist among those cells.
    """

    cells: set
    mines: int

@dataclass
class ComponentResult:
    total_solutions: int

    # cell -> {k -> number of assignments with k mines where this cell is a mine}
    mine_counts: dict[tuple[int, int], dict[int, int]]

    # k -> number of valid assignments with exactly k mines
    solutions_by_mines: dict[int, int]