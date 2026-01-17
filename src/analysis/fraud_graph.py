"""
Fraud Graph Module

NetworkX-based fraud pattern graph for cross-institution visualization.
Represents relationships between fraud patterns, entities, and institutions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
import hashlib
import json

try:
    import networkx as nx
except ImportError:
    nx = None  # Will raise error on use

from src.core.logging import get_logger
from src.core.types import RiskScore

logger = get_logger(__name__)


class NodeType(str, Enum):
    """Types of nodes in the fraud graph."""
    
    TRANSACTION = "transaction"
    CARD = "card"
    DEVICE = "device"
    MERCHANT = "merchant"
    PATTERN = "pattern"
    BANK = "bank"
    IP_ADDRESS = "ip_address"
    LOCATION = "location"


class EdgeType(str, Enum):
    """Types of edges in the fraud graph."""
    
    USES_CARD = "uses_card"
    USES_DEVICE = "uses_device"
    AT_MERCHANT = "at_merchant"
    FROM_IP = "from_ip"
    AT_LOCATION = "at_location"
    LINKED_TO = "linked_to"
    SIMILAR_TO = "similar_to"
    SAME_PATTERN = "same_pattern"
    CROSS_BANK = "cross_bank"
    PROPAGATES_TO = "propagates_to"


@dataclass
class FraudEntity:
    """An entity involved in potential fraud."""
    
    id: str
    entity_type: NodeType
    bank_id: str
    first_seen: datetime
    last_seen: datetime
    risk_score: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    fraud_confirmed: bool = False


@dataclass
class FraudLink:
    """A link between two fraud entities."""
    
    source_id: str
    target_id: str
    link_type: EdgeType
    weight: float = 1.0
    first_seen: datetime = field(default_factory=datetime.utcnow)
    last_seen: datetime = field(default_factory=datetime.utcnow)
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CrossBankPattern:
    """A fraud pattern detected across multiple banks."""
    
    pattern_id: str
    pattern_type: str
    banks_involved: List[str]
    first_detection: datetime
    propagation_timeline: List[Tuple[str, datetime]]  # (bank_id, detection_time)
    shared_entities: List[str]  # Entity IDs (hashed for privacy)
    risk_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class FraudGraph:
    """
    Graph-based representation of fraud patterns across institutions.
    
    Enables:
    - Cross-bank pattern detection
    - Entity relationship analysis
    - Fraud propagation tracking
    - Privacy-preserving pattern sharing
    """
    
    def __init__(self):
        """Initialize the fraud graph."""
        if nx is None:
            raise ImportError("NetworkX is required: pip install networkx")
        
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._entities: Dict[str, FraudEntity] = {}
        self._cross_bank_patterns: List[CrossBankPattern] = []
        self._bank_subgraphs: Dict[str, Set[str]] = {}  # bank_id -> set of node IDs
        
        logger.info("Fraud graph initialized")
    
    def add_entity(self, entity: FraudEntity) -> str:
        """
        Add an entity to the graph.
        
        Returns the entity ID.
        """
        self._entities[entity.id] = entity
        
        # Add node to graph
        self.graph.add_node(
            entity.id,
            node_type=entity.entity_type.value,
            bank_id=entity.bank_id,
            risk_score=entity.risk_score,
            first_seen=entity.first_seen.isoformat(),
            last_seen=entity.last_seen.isoformat(),
            fraud_confirmed=entity.fraud_confirmed,
            **entity.attributes,
        )
        
        # Track by bank
        if entity.bank_id not in self._bank_subgraphs:
            self._bank_subgraphs[entity.bank_id] = set()
        self._bank_subgraphs[entity.bank_id].add(entity.id)
        
        logger.debug(
            "Entity added to fraud graph",
            entity_id=entity.id,
            entity_type=entity.entity_type.value,
            bank_id=entity.bank_id,
        )
        
        return entity.id
    
    def add_link(self, link: FraudLink) -> None:
        """Add a link between entities."""
        if link.source_id not in self.graph:
            logger.warning("Source entity not found", source_id=link.source_id)
            return
        
        if link.target_id not in self.graph:
            logger.warning("Target entity not found", target_id=link.target_id)
            return
        
        self.graph.add_edge(
            link.source_id,
            link.target_id,
            link_type=link.link_type.value,
            weight=link.weight,
            first_seen=link.first_seen.isoformat(),
            last_seen=link.last_seen.isoformat(),
            **link.attributes,
        )
    
    def add_transaction(
        self,
        transaction_id: str,
        bank_id: str,
        card_hash: str,
        device_hash: str,
        merchant_id: str,
        timestamp: datetime,
        risk_score: float,
        fraud_confirmed: bool = False,
        location: Optional[Tuple[float, float]] = None,
        ip_hash: Optional[str] = None,
    ) -> None:
        """
        Add a transaction and its related entities to the graph.
        
        Automatically creates nodes and links for:
        - Transaction
        - Card
        - Device
        - Merchant
        - Location (optional)
        - IP Address (optional)
        """
        # Add transaction node
        tx_entity = FraudEntity(
            id=f"tx:{transaction_id}",
            entity_type=NodeType.TRANSACTION,
            bank_id=bank_id,
            first_seen=timestamp,
            last_seen=timestamp,
            risk_score=risk_score,
            fraud_confirmed=fraud_confirmed,
        )
        self.add_entity(tx_entity)
        
        # Add card node
        card_entity = FraudEntity(
            id=f"card:{card_hash}",
            entity_type=NodeType.CARD,
            bank_id=bank_id,
            first_seen=timestamp,
            last_seen=timestamp,
            risk_score=0.0,
        )
        if card_entity.id not in self.graph:
            self.add_entity(card_entity)
        else:
            self._update_entity_last_seen(card_entity.id, timestamp)
        
        self.add_link(FraudLink(
            source_id=tx_entity.id,
            target_id=card_entity.id,
            link_type=EdgeType.USES_CARD,
            first_seen=timestamp,
            last_seen=timestamp,
        ))
        
        # Add device node
        device_entity = FraudEntity(
            id=f"device:{device_hash}",
            entity_type=NodeType.DEVICE,
            bank_id=bank_id,
            first_seen=timestamp,
            last_seen=timestamp,
            risk_score=0.0,
        )
        if device_entity.id not in self.graph:
            self.add_entity(device_entity)
        else:
            self._update_entity_last_seen(device_entity.id, timestamp)
        
        self.add_link(FraudLink(
            source_id=tx_entity.id,
            target_id=device_entity.id,
            link_type=EdgeType.USES_DEVICE,
            first_seen=timestamp,
            last_seen=timestamp,
        ))
        
        # Add merchant node
        merchant_entity = FraudEntity(
            id=f"merchant:{merchant_id}",
            entity_type=NodeType.MERCHANT,
            bank_id="shared",  # Merchants can be shared across banks
            first_seen=timestamp,
            last_seen=timestamp,
            risk_score=0.0,
        )
        if merchant_entity.id not in self.graph:
            self.add_entity(merchant_entity)
        else:
            self._update_entity_last_seen(merchant_entity.id, timestamp)
        
        self.add_link(FraudLink(
            source_id=tx_entity.id,
            target_id=merchant_entity.id,
            link_type=EdgeType.AT_MERCHANT,
            first_seen=timestamp,
            last_seen=timestamp,
        ))
        
        # Add location if provided
        if location:
            loc_hash = hashlib.md5(f"{location[0]:.2f},{location[1]:.2f}".encode()).hexdigest()[:8]
            loc_entity = FraudEntity(
                id=f"loc:{loc_hash}",
                entity_type=NodeType.LOCATION,
                bank_id="shared",
                first_seen=timestamp,
                last_seen=timestamp,
                attributes={'lat': location[0], 'lon': location[1]},
            )
            if loc_entity.id not in self.graph:
                self.add_entity(loc_entity)
            
            self.add_link(FraudLink(
                source_id=tx_entity.id,
                target_id=loc_entity.id,
                link_type=EdgeType.AT_LOCATION,
                first_seen=timestamp,
                last_seen=timestamp,
            ))
        
        # Add IP if provided
        if ip_hash:
            ip_entity = FraudEntity(
                id=f"ip:{ip_hash}",
                entity_type=NodeType.IP_ADDRESS,
                bank_id=bank_id,
                first_seen=timestamp,
                last_seen=timestamp,
            )
            if ip_entity.id not in self.graph:
                self.add_entity(ip_entity)
            else:
                self._update_entity_last_seen(ip_entity.id, timestamp)
            
            self.add_link(FraudLink(
                source_id=tx_entity.id,
                target_id=ip_entity.id,
                link_type=EdgeType.FROM_IP,
                first_seen=timestamp,
                last_seen=timestamp,
            ))
    
    def _update_entity_last_seen(self, entity_id: str, timestamp: datetime) -> None:
        """Update the last_seen timestamp for an entity."""
        if entity_id in self._entities:
            self._entities[entity_id].last_seen = timestamp
            self.graph.nodes[entity_id]['last_seen'] = timestamp.isoformat()
    
    def find_connected_entities(
        self,
        entity_id: str,
        max_depth: int = 3,
        min_risk_score: float = 0.0,
    ) -> List[str]:
        """
        Find all entities connected to a given entity within max_depth.
        """
        if entity_id not in self.graph:
            return []
        
        connected = set()
        current_level = {entity_id}
        
        for _ in range(max_depth):
            next_level = set()
            for node in current_level:
                # Get all neighbors (both directions in directed graph)
                neighbors = set(self.graph.successors(node)) | set(self.graph.predecessors(node))
                
                for neighbor in neighbors:
                    if neighbor not in connected:
                        risk = self.graph.nodes[neighbor].get('risk_score', 0)
                        if risk >= min_risk_score:
                            next_level.add(neighbor)
            
            connected.update(current_level)
            current_level = next_level
        
        connected.update(current_level)
        connected.discard(entity_id)  # Remove the starting entity
        
        return list(connected)
    
    def detect_cross_bank_patterns(
        self,
        min_shared_entities: int = 2,
        time_window_hours: float = 48.0,
    ) -> List[CrossBankPattern]:
        """
        Detect fraud patterns that span multiple banks.
        
        Looks for shared entities (merchants, devices, etc.) involved
        in suspicious activity across banks.
        """
        patterns = []
        
        # Find shared entities (nodes connected to transactions from multiple banks)
        shared_entities: Dict[str, Set[str]] = {}  # entity_id -> set of bank_ids
        
        for node_id, data in self.graph.nodes(data=True):
            if data.get('node_type') == NodeType.TRANSACTION.value:
                continue  # Skip transactions themselves
            
            # Find which banks have transactions connected to this entity
            connected_txs = [
                n for n in self.graph.predecessors(node_id)
                if self.graph.nodes[n].get('node_type') == NodeType.TRANSACTION.value
            ]
            
            banks_involved = set()
            for tx_id in connected_txs:
                bank = self.graph.nodes[tx_id].get('bank_id')
                if bank:
                    banks_involved.add(bank)
            
            if len(banks_involved) >= 2:
                shared_entities[node_id] = banks_involved
        
        # Group shared entities by bank combinations
        bank_combos: Dict[frozenset, List[str]] = {}
        for entity_id, banks in shared_entities.items():
            combo = frozenset(banks)
            if combo not in bank_combos:
                bank_combos[combo] = []
            bank_combos[combo].append(entity_id)
        
        # Create patterns from significant groupings
        for banks, entities in bank_combos.items():
            if len(entities) >= min_shared_entities:
                # Find propagation timeline
                timeline = []
                for bank in banks:
                    # Find earliest fraud in this bank connected to these entities
                    earliest = None
                    for entity_id in entities:
                        for tx_id in self.graph.predecessors(entity_id):
                            tx_data = self.graph.nodes[tx_id]
                            if tx_data.get('bank_id') == bank and tx_data.get('fraud_confirmed'):
                                tx_time = datetime.fromisoformat(tx_data['first_seen'])
                                if earliest is None or tx_time < earliest:
                                    earliest = tx_time
                    
                    if earliest:
                        timeline.append((bank, earliest))
                
                timeline.sort(key=lambda x: x[1])
                
                pattern = CrossBankPattern(
                    pattern_id=hashlib.md5(
                        f"{sorted(banks)}:{sorted(entities)}".encode()
                    ).hexdigest()[:12],
                    pattern_type=self._infer_pattern_type(entities),
                    banks_involved=list(banks),
                    first_detection=timeline[0][1] if timeline else datetime.utcnow(),
                    propagation_timeline=timeline,
                    shared_entities=entities,
                    risk_score=self._calculate_pattern_risk(entities),
                )
                
                patterns.append(pattern)
                self._cross_bank_patterns.append(pattern)
        
        logger.info(
            "Cross-bank patterns detected",
            n_patterns=len(patterns),
            n_shared_entities=len(shared_entities),
        )
        
        return patterns
    
    def _infer_pattern_type(self, entity_ids: List[str]) -> str:
        """Infer the pattern type from the entities involved."""
        type_counts = {t.value: 0 for t in NodeType}
        
        for entity_id in entity_ids:
            if entity_id in self.graph:
                node_type = self.graph.nodes[entity_id].get('node_type')
                if node_type:
                    type_counts[node_type] += 1
        
        dominant = max(type_counts, key=type_counts.get)
        
        pattern_mapping = {
            NodeType.DEVICE.value: "device_reuse",
            NodeType.MERCHANT.value: "merchant_cluster",
            NodeType.IP_ADDRESS.value: "ip_velocity",
            NodeType.CARD.value: "card_testing",
            NodeType.LOCATION.value: "geo_cluster",
        }
        
        return pattern_mapping.get(dominant, "mixed_pattern")
    
    def _calculate_pattern_risk(self, entity_ids: List[str]) -> float:
        """Calculate aggregate risk score for a pattern."""
        risks = []
        for entity_id in entity_ids:
            if entity_id in self._entities:
                risks.append(self._entities[entity_id].risk_score)
        
        if not risks:
            return 0.0
        
        # Weighted average with boost for multiple high-risk entities
        avg_risk = sum(risks) / len(risks)
        high_risk_count = sum(1 for r in risks if r > 0.7)
        boost = min(0.2, high_risk_count * 0.05)
        
        return min(1.0, avg_risk + boost)
    
    def get_bank_subgraph(self, bank_id: str) -> nx.MultiDiGraph:
        """Get a subgraph containing only entities from a specific bank."""
        if bank_id not in self._bank_subgraphs:
            return nx.MultiDiGraph()
        
        nodes = self._bank_subgraphs[bank_id]
        return self.graph.subgraph(nodes).copy()
    
    def get_high_risk_subgraph(self, min_risk: float = 0.7) -> nx.MultiDiGraph:
        """Get a subgraph of high-risk entities and their connections."""
        high_risk_nodes = [
            node_id for node_id, data in self.graph.nodes(data=True)
            if data.get('risk_score', 0) >= min_risk or data.get('fraud_confirmed', False)
        ]
        
        # Include immediate neighbors
        nodes_to_include = set(high_risk_nodes)
        for node in high_risk_nodes:
            nodes_to_include.update(self.graph.successors(node))
            nodes_to_include.update(self.graph.predecessors(node))
        
        return self.graph.subgraph(nodes_to_include).copy()
    
    def export_for_visualization(self) -> Dict[str, Any]:
        """
        Export graph data for visualization.
        
        Returns data in a format suitable for D3.js, vis.js, or similar.
        """
        nodes = []
        for node_id, data in self.graph.nodes(data=True):
            nodes.append({
                'id': node_id,
                'type': data.get('node_type', 'unknown'),
                'bank': data.get('bank_id', 'unknown'),
                'risk': data.get('risk_score', 0),
                'fraud': data.get('fraud_confirmed', False),
            })
        
        edges = []
        for source, target, data in self.graph.edges(data=True):
            edges.append({
                'source': source,
                'target': target,
                'type': data.get('link_type', 'unknown'),
                'weight': data.get('weight', 1.0),
            })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'cross_bank_patterns': [
                {
                    'id': p.pattern_id,
                    'type': p.pattern_type,
                    'banks': p.banks_involved,
                    'risk': p.risk_score,
                    'entities': p.shared_entities,
                }
                for p in self._cross_bank_patterns
            ],
            'stats': {
                'total_nodes': len(nodes),
                'total_edges': len(edges),
                'n_banks': len(self._bank_subgraphs),
                'n_cross_bank_patterns': len(self._cross_bank_patterns),
            },
        }
    
    def export_graphml(self, filepath: str) -> None:
        """Export graph to GraphML format for external tools."""
        nx.write_graphml(self.graph, filepath)
        logger.info("Graph exported to GraphML", filepath=filepath)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get graph statistics."""
        return {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'banks': len(self._bank_subgraphs),
            'cross_bank_patterns': len(self._cross_bank_patterns),
            'node_types': {
                t.value: sum(
                    1 for _, d in self.graph.nodes(data=True)
                    if d.get('node_type') == t.value
                )
                for t in NodeType
            },
            'high_risk_entities': sum(
                1 for _, d in self.graph.nodes(data=True)
                if d.get('risk_score', 0) >= 0.7
            ),
            'confirmed_fraud': sum(
                1 for _, d in self.graph.nodes(data=True)
                if d.get('fraud_confirmed', False)
            ),
        }
