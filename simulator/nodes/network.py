"""
Network topology and communication models.
"""

from typing import Dict, List, Optional, Tuple, Set
import numpy as np
from dataclasses import dataclass
from simulator.core.types import Tier, Protocol
from .edge_node import EdgeNode, NodePool


@dataclass
class NetworkLink:
    """Represents a network connection between two nodes."""
    from_node_id: str
    to_node_id: str
    latency_ms: float
    bandwidth_mbps: float
    protocol: Protocol
    packet_loss_rate: float = 0.0
    jitter_ms: float = 0.0
    is_bidirectional: bool = True


class NetworkTopology:
    """
    Models the network topology and communication between nodes.
    Supports hierarchical multi-tier model and mesh topology.
    """
    
    def __init__(self, node_pool: NodePool, rng: np.random.RandomState):
        """
        Initialize network topology.
        
        Args:
            node_pool: Pool of nodes in topology
            rng: Random number generator for stochastic network effects
        """
        self.node_pool = node_pool
        self.rng = rng
        
        # Adjacency information
        self.links: Dict[Tuple[str, str], NetworkLink] = {}  # (from, to) -> Link
        self.neighbors: Dict[str, List[str]] = {}  # node_id -> list of neighbor IDs
        
        # Network state
        self.link_states: Dict[Tuple[str, str], Dict] = {}  # (from, to) -> state
    
    def add_link(self, link: NetworkLink) -> None:
        """Add a network link."""
        key = (link.from_node_id, link.to_node_id)
        self.links[key] = link
        
        # Initialize neighbor lists
        if link.from_node_id not in self.neighbors:
            self.neighbors[link.from_node_id] = []
        if link.to_node_id not in self.neighbors:
            self.neighbors[link.to_node_id] = []
        
        # Add neighbors
        if link.to_node_id not in self.neighbors[link.from_node_id]:
            self.neighbors[link.from_node_id].append(link.to_node_id)
        
        if link.is_bidirectional:
            reverse_key = (link.to_node_id, link.from_node_id)
            self.links[reverse_key] = NetworkLink(
                from_node_id=link.to_node_id,
                to_node_id=link.from_node_id,
                latency_ms=link.latency_ms,
                bandwidth_mbps=link.bandwidth_mbps,
                protocol=link.protocol,
                packet_loss_rate=link.packet_loss_rate,
                jitter_ms=link.jitter_ms,
                is_bidirectional=False,
            )
            if link.from_node_id not in self.neighbors[link.to_node_id]:
                self.neighbors[link.to_node_id].append(link.from_node_id)
    
    def get_link(self, from_node_id: str, to_node_id: str) -> Optional[NetworkLink]:
        """Get link between two nodes."""
        return self.links.get((from_node_id, to_node_id))
    
    def has_path(self, from_node_id: str, to_node_id: str) -> bool:
        """Check if path exists between nodes."""
        if from_node_id == to_node_id:
            return True
        
        visited: Set[str] = set()
        queue = [from_node_id]
        
        while queue:
            current = queue.pop(0)
            if current == to_node_id:
                return True
            
            if current in visited:
                continue
            visited.add(current)
            
            neighbors = self.neighbors.get(current, [])
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append(neighbor)
        
        return False
    
    def find_shortest_path(
        self,
        from_node_id: str,
        to_node_id: str,
        metric: str = "hops"
    ) -> List[str]:
        """
        Find shortest path between two nodes.
        
        Args:
            from_node_id: Source node
            to_node_id: Destination node
            metric: "hops" (unweighted) or "latency" (weighted by latency)
        
        Returns:
            List of node IDs representing path, or empty list if no path
        """
        if from_node_id == to_node_id:
            return [from_node_id]
        
        # BFS for hops metric
        if metric == "hops":
            visited: Set[str] = set()
            queue = [(from_node_id, [from_node_id])]
            
            while queue:
                current, path = queue.pop(0)
                
                if current == to_node_id:
                    return path
                
                if current in visited:
                    continue
                visited.add(current)
                
                for neighbor in self.neighbors.get(current, []):
                    if neighbor not in visited:
                        queue.append((neighbor, path + [neighbor]))
        
        # Dijkstra for latency metric
        elif metric == "latency":
            distances = {node_id: float('inf') for node_id in self.node_pool.nodes}
            distances[from_node_id] = 0
            previous = {node_id: None for node_id in self.node_pool.nodes}
            unvisited = set(self.node_pool.nodes.keys())
            
            while unvisited:
                current = min(unvisited, key=lambda n: distances[n])
                
                if distances[current] == float('inf'):
                    break
                
                if current == to_node_id:
                    # Reconstruct path
                    path = []
                    node = to_node_id
                    while node is not None:
                        path.insert(0, node)
                        node = previous[node]
                    return path
                
                unvisited.remove(current)
                
                for neighbor in self.neighbors.get(current, []):
                    if neighbor in unvisited:
                        link = self.get_link(current, neighbor)
                        if link:
                            alt_distance = distances[current] + link.latency_ms
                            if alt_distance < distances[neighbor]:
                                distances[neighbor] = alt_distance
                                previous[neighbor] = current
        
        return []
    
    def get_route_latency_ms(self, path: List[str]) -> float:
        """Calculate total latency for a route."""
        total_latency = 0.0
        
        for i in range(len(path) - 1):
            link = self.get_link(path[i], path[i + 1])
            if link:
                total_latency += link.latency_ms
        
        return total_latency
    
    def get_route_bandwidth_mbps(self, path: List[str]) -> float:
        """Get bottleneck bandwidth along a route."""
        if len(path) < 2:
            return float('inf')
        
        min_bandwidth = float('inf')
        
        for i in range(len(path) - 1):
            link = self.get_link(path[i], path[i + 1])
            if link:
                min_bandwidth = min(min_bandwidth, link.bandwidth_mbps)
        
        return min_bandwidth
    
    def calculate_transfer_time_ms(
        self,
        from_node_id: str,
        to_node_id: str,
        data_size_kb: float,
    ) -> float:
        """
        Calculate data transfer time between nodes including routing.
        
        Args:
            from_node_id: Source node
            to_node_id: Destination node
            data_size_kb: Data size in kilobytes
        
        Returns:
            Transfer time in milliseconds
        """
        path = self.find_shortest_path(from_node_id, to_node_id, metric="latency")
        
        if not path:
            return float('inf')
        
        latency_ms = self.get_route_latency_ms(path)
        bandwidth_mbps = self.get_route_bandwidth_mbps(path)
        
        if bandwidth_mbps == 0:
            return float('inf')
        
        # Convert KB to Mb: KB * 8 bits/byte / 1024 = Mb
        data_mb = data_size_kb / 128.0
        transfer_time_ms = (data_mb / bandwidth_mbps) * 1000.0
        
        return latency_ms + transfer_time_ms
    
    def degrade_link(
        self,
        from_node_id: str,
        to_node_id: str,
        bandwidth_factor: float,
        latency_factor: float = 1.0
    ) -> None:
        """
        Simulate network degradation (reduced bandwidth, increased latency).
        
        Args:
            from_node_id: Source node
            to_node_id: Destination node
            bandwidth_factor: Multiply bandwidth by this factor (e.g., 0.1 for 10x reduction)
            latency_factor: Multiply latency by this factor
        """
        link = self.get_link(from_node_id, to_node_id)
        if link:
            link.bandwidth_mbps *= bandwidth_factor
            link.latency_ms *= latency_factor
    
    def restore_link(self, from_node_id: str, to_node_id: str) -> None:
        """Restore link to original specifications."""
        # This would require storing original values; simplified for now
        pass
    
    def get_network_diameter(self) -> float:
        """Get maximum latency between any two nodes in network."""
        max_latency = 0.0
        
        for node1_id in self.node_pool.nodes:
            for node2_id in self.node_pool.nodes:
                if node1_id != node2_id:
                    path = self.find_shortest_path(node1_id, node2_id)
                    if path:
                        latency = self.get_route_latency_ms(path)
                        max_latency = max(max_latency, latency)
        
        return max_latency
    
    def create_mesh_topology(self, nodes_in_zone: List[str], latency_ms: float = 2.0, bandwidth_mbps: float = 100.0) -> None:
        """Create mesh topology between nodes in same zone."""
        for i, node1_id in enumerate(nodes_in_zone):
            for node2_id in nodes_in_zone[i + 1:]:
                link = NetworkLink(
                    from_node_id=node1_id,
                    to_node_id=node2_id,
                    latency_ms=latency_ms,
                    bandwidth_mbps=bandwidth_mbps,
                    protocol=Protocol.ETHERNET,
                    is_bidirectional=True,
                )
                self.add_link(link)
