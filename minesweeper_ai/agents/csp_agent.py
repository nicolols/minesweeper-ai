from __future__ import annotations
from dataclasses import dataclass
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

        # Generate frontier and constraints
        frontier = self._get_frontier(obs)
        constraints = self._get_constraints(obs, self.known_mines)

        # Connected components

        # Constraint satisfaction

        # Probability calculation
        num_interior = rows * cols - len(frontier) - len(hidden_cells)

        # Select move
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