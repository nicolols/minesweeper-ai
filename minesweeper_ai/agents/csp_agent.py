from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from ..core import Move, Observation, neighbors
from .base import Agent

class CSPAgent(Agent):
    """
    Agent 3: exact frontier enumeration + global mine-count weighting
    
    TODO
    """
    name = "csp"

    def __init__(self, use_global_count: bool = True):
        self.use_global_count = use_global_count
        self.known_mines = set()
        self.known_safe = set()

    def reset(self):
        super.reset()
        self.known_mines.clear()
        self.known_safe.clear()

    def act(self, obs: Observation) -> Move:
        grid = obs.grid
        n_mines = obs.n_mines
        rows = obs.rows
        cols = obs.cols
        hidden_cells = obs.hidden_cells()

        # Update internal knowledge
        self._update_knowledge(obs)

        # Run cheap deterministic rules from Agent 1
        # TODO
        # If we found a guaranteed safe cell, reveal it
        if self.known_safe:
            cell = next(iter(self.known_safe))
            return Move(cell)

        # Generate frontier and constraints
        frontier = self._get_frontier(obs)
        constraints = self._get_constraints(obs, self.known_mines)

        # Find components
        graph = self._build_graph(frontier, constraints)
        components = self._find_components(graph)

        # Enumerate each component
        component_constraints = self._get_component_constraints(components, constraints)

        for component, constaints_for_component in zip(components, component_constraints):
            result = self._enumerate_component(component, constaints_for_component)

        # Combine component distributions

        # Probability calculation
        num_interior = rows * cols - len(frontier) - len(hidden_cells)

        # Update known mines and safe cells
        # If we found a guaranteed safe cell, reveal it
        if self.known_safe:
            cell = next(iter(self.known_safe))
            return Move(cell)
        
        # Otherwise select lowest-risk cell
        #return Move(cell=cell, is_guess=, risk=)
        raise NotImplementedError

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

    def _enumerate_component(component: set, constaints: list[Constraint]):
        """
        Brute force enumeration of assignments of mines to cells.
        This does not prune during assignment, so it is exponential with 2^n possible assignments.

        Returns:
            total_solutions: the number of valid assignments
            mine_counts: a map containing the number of valid assignments where each cell is a mine
            solutions_by_mines: a map containing the number of valid assignments with exactly k mines

        """

        cells = list(component)
        total_solutions = 0
        mine_counts = {cell: 0 for cell in cells}
        solutions_by_mines = {}

        # Brute force assignment on mines to cells in the component
        for assignment in product([0, 1], repeat=len(cells)):
            assignment_map = dict(zip(cells, assignment))
            valid = True

            for constraint in constaints:
                total = sum(assignment_map[cell] for cell in constaints.cells)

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
            num_mines = sum(assignment)
            # We have found one more assignment using num_mines
            solutions_by_mines[num_mines] = solutions_by_mines.get(num_mines, 0) + 1

            for cell, is_mine in assignment_map.items():
                # We have found one more assignment where cell is a mine
                if is_mine:
                    mine_counts[cell] += 1

        return total_solutions, mine_counts, solutions_by_mines

    def _update_knowledge(self, obs: Observation):
        # Remove cells that have been revealed
        self.known_safe.intersection_update(set(obs.hidden_cells))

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