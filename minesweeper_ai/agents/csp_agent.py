from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from collections import defaultdict
from math import comb
import numpy as np
from ..core import BoardConfig, Move, Observation, neighbors
from .base import Agent

class CSPAgent(Agent):
    """
    Agent 3: exact frontier enumeration + global mine-count weighting
    
    TODO
    """
    name = "csp"

    def __init__(self, use_global_count: bool = True):
        self.use_global_count = use_global_count
        self.global_mines = None
        self.known_mines = set()
        self.known_safe = set()

    def reset(self, config: BoardConfig, rng: np.random.Generator):
        super().reset(config, rng)
        self.global_mines = self.config.n_mines
        self.known_mines.clear()
        self.known_safe.clear()

    def act(self, obs: Observation) -> Move:
        grid = obs.grid
        n_mines = obs.n_mines
        rows = obs.rows
        cols = obs.cols
        hidden = obs.hidden_cells()
        unknown = set(hidden) - self.known_safe - self.known_mines

        # Update internal knowledge
        self._update_knowledge(obs)

        # Run cheap deterministic rules from Agent 1
        # TODO
        # If we found a guaranteed safe cell, reveal it
        if self.known_safe:
            cell = next(iter(self.known_safe))
            return Move(cell)

        # Generate frontier, interior, and constraints
        frontier = self._get_frontier(obs) & unknown
        interior = unknown - frontier
        constraints = self._get_constraints(obs, self.known_mines)

        # Find components
        graph = self._build_graph(frontier, constraints)
        components = self._find_components(graph)

        # Enumerate each component
        component_constraints = self._get_component_constraints(components, constraints)
        distributions = []

        for component, constaints_for_component in zip(components, component_constraints):
            result = self._enumerate_component(component, constaints_for_component)
            distributions.append(result)

        # Combine component distributions
        dp = self._combine_components(distributions)

        # Probability calculation
        num_interior = len(interior)
        remaining_mines = self.global_mines - len(self.known_mines)
        Z = self._total_configurations(dp, num_interior, remaining_mines)

        # For each cell
        probabilities = self._calculate_probabilities(distributions, dp, Z, remaining_mines, frontier, interior)

        # Update known mines and safe cells
        self._update_deductions(probabilities)

        # If we found a guaranteed safe cell, reveal it
        if self.known_safe:
            cell = next(iter(self.known_safe))
            return Move(cell)
        
        # Otherwise select lowest-risk cell
        #return Move(cell=cell, is_guess=, risk=)
        raise NotImplementedError

    @staticmethod
    def _get_frontier(obs: Observation) -> set:
        """
        Returns the frontier of an observation.
        The frontier is the set of hidden cells adjacent to a revealed number.
        """

        rows = obs.rows
        cols = obs.cols
        frontier = set()
        
        for r in range(rows):
            for c in range (cols):
                cell = (r, c)
                if obs.is_revealed(cell):
                    for neighbor in neighbors(cell, rows, cols):
                        if not obs.is_revealed(neighbor):
                            frontier.add(neighbor)

        return frontier

    @staticmethod
    def _get_constraints(obs: Observation, known_mines: set) -> list[Constraint]:
        """
        Returns a list of constraints obtained from the given observation.
        Known mines are not included in constraints.
        """

        constraints = []

        rows = obs.rows
        cols = obs.cols

        for r in range(rows):
            for c in range(cols):
                cell = (r, c)

                if not obs.is_revealed(cell):
                    continue

                hidden_neighbors = set()
                known_mine_count = 0

                for neighbor in neighbors(cell, rows, cols):
                    if not obs.is_revealed(neighbor):
                        if neighbor in known_mines:
                            known_mine_count += 1
                        else:
                            hidden_neighbors.add(neighbors)

                remaining_mines = obs.grid[r, c] - known_mine_count

                if hidden_neighbors:
                    constraints.append(Constraint(cells=hidden_neighbors, mines=remaining_mines))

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
    def _enumerate_component(component: set, constaints: list[Constraint]) -> ComponentResult:
        """
        Brute force enumeration of assignments of mines to cells.
        This does not prune during assignment, so it is exponential with 2^n possible assignments.

        Returns a ComponentResult where
            total_solutions: the number of valid assignments
            mine_counts: a map containing the number of valid assignments with k mines where each cell is a mine
            solutions_by_mines: a map containing the number of valid assignments with exactly k mines
        """

        cells = list(component)
        total_solutions = 0
        mine_counts = {cell: defaultdict(int) for cell in cells}
        solutions_by_mines = defaultdict(int)

        # Brute force assignment on mines to cells in the component
        for assignment in product([0, 1], repeat=len(cells)):
            assignment_map = dict(zip(cells, assignment))
            valid = True

            for constraint in constaints:
                total = sum(assignment_map[cell] for cell in constraint.cells)

                # If the number of mines in the proposed assignment does not
                # match the number of mines defined in the constraint, then
                # the assignment is not valid
                if total != constraint.mines:
                    valid = False
                    break

            if not valid:
                continue

            # If the assignment satisfies all the constraints on this component
            # We have found one more valid assignment
            total_solutions += 1
            k = sum(assignment)
            # We have found one more assignment using k mines
            solutions_by_mines[k] += 1

            for cell, is_mine in assignment_map.items():
                # We have found one more assignment with k mines where cell is a mine
                if is_mine:
                    mine_counts[cell][k] += 1

        return ComponentResult(
            total_solutions=total_solutions,
            solutions_by_mines=dict(solutions_by_mines),
            mine_counts={
                cell: dict(counts)
                for cell, counts in mine_counts.items()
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
    def _calculate_probabilities(distributions: list[ComponentResult], dp, Z: int, M: int, frontier: set, interior: set) -> dict[tuple[int, int], float]:
        """
        Calculates the probabilities of frontier and interior cells being mines.
        """
        
        probabilities = {}

        for cell in frontier:
            count = 0
            for distribution in distributions:
                cell_mine_counts = distribution.mine_counts.get(cell, None)
                if cell_mine_counts:
                    count += sum(cell_mine_counts.values())

            probabilities[cell] = count / Z

        U = len(interior)

        exp_interior_mines = sum(
            ways * comb(U, M - k) * (M - k)
            for k, ways in dp.items()
            if 0 <= M - k <= U
        ) / Z

        interior_prob = exp_interior_mines / U
        for cell in interior:
            probabilities[cell] = interior_prob

        return probabilities

    def _update_deductions(self, probabilities: dict[tuple[int, int], float]):
        """
        Updates internal knowledge based on the given probabilities of cells being mines.
        """
        
        for cell, p in probabilities.items():
            if p == 0:
                self.known_safe.add(cell)
            if p == 1:
                self.known_mines.add(cell)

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