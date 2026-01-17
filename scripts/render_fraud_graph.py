#!/usr/bin/env python3
"""
Fraud Graph Rendering Script

Renders the cross-institution fraud graph as a visualization.
Generates both static (PNG) and interactive (HTML) outputs.

Usage:
    python scripts/render_fraud_graph.py [--output-dir outputs] [--format png,html]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.fraud_graph import (
    FraudGraph,
    FraudEntity,
    FraudLink,
    CrossBankPattern,
    NodeType,
    EdgeType,
)
from src.core.logging import get_logger

logger = get_logger(__name__)


def generate_sample_data(graph: FraudGraph, n_transactions: int = 100) -> None:
    """
    Generate sample fraud data for visualization demo.
    
    Creates a realistic graph with:
    - 3 banks with different fraud patterns
    - Cross-bank fraud rings
    - Shared merchants and devices
    """
    import random
    import hashlib
    
    random.seed(42)
    
    banks = ['bank_a', 'bank_b', 'bank_c']
    merchants = [f'merchant_{i}' for i in range(20)]
    
    # Some merchants are "risky" - shared across fraud patterns
    risky_merchants = merchants[:5]
    
    # Generate cards and devices per bank
    cards_per_bank = {bank: [f'{bank}_card_{i}' for i in range(30)] for bank in banks}
    devices_per_bank = {bank: [f'{bank}_device_{i}' for i in range(25)] for bank in banks}
    
    # Some devices are shared (fraud ring)
    shared_devices = [f'shared_device_{i}' for i in range(5)]
    
    base_time = datetime.utcnow() - timedelta(hours=48)
    
    for i in range(n_transactions):
        bank = random.choice(banks)
        timestamp = base_time + timedelta(minutes=i * 5)
        
        # Determine if this is a fraud transaction
        is_fraud = random.random() < 0.05  # 5% fraud rate
        
        if is_fraud:
            # Fraud transactions use risky merchants and potentially shared devices
            merchant = random.choice(risky_merchants)
            
            # 30% chance of using shared device (cross-bank fraud ring)
            if random.random() < 0.3:
                device = hashlib.md5(random.choice(shared_devices).encode()).hexdigest()[:12]
            else:
                device = hashlib.md5(random.choice(devices_per_bank[bank]).encode()).hexdigest()[:12]
            
            risk_score = random.uniform(0.7, 0.99)
        else:
            merchant = random.choice(merchants)
            device = hashlib.md5(random.choice(devices_per_bank[bank]).encode()).hexdigest()[:12]
            risk_score = random.uniform(0.01, 0.3)
        
        card = hashlib.md5(random.choice(cards_per_bank[bank]).encode()).hexdigest()[:12]
        
        graph.add_transaction(
            transaction_id=f'tx_{i:06d}',
            bank_id=bank,
            card_hash=card,
            device_hash=device,
            merchant_id=merchant,
            timestamp=timestamp,
            risk_score=risk_score,
            fraud_confirmed=is_fraud,
            location=(
                37.7749 + random.uniform(-0.5, 0.5),
                -122.4194 + random.uniform(-0.5, 0.5),
            ) if random.random() > 0.3 else None,
        )
    
    logger.info(
        "Sample data generated",
        n_transactions=n_transactions,
        n_banks=len(banks),
    )


def render_matplotlib(graph: FraudGraph, output_path: Path) -> None:
    """Render graph using matplotlib."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError:
        logger.error("matplotlib or networkx not installed")
        return
    
    # Get high-risk subgraph for cleaner visualization
    subgraph = graph.get_high_risk_subgraph(min_risk=0.5)
    
    if subgraph.number_of_nodes() == 0:
        logger.warning("No high-risk nodes to visualize")
        subgraph = graph.graph
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    
    # Color mapping by node type
    color_map = {
        NodeType.TRANSACTION.value: '#e74c3c',  # Red
        NodeType.CARD.value: '#3498db',         # Blue
        NodeType.DEVICE.value: '#2ecc71',       # Green
        NodeType.MERCHANT.value: '#f39c12',     # Orange
        NodeType.IP_ADDRESS.value: '#9b59b6',   # Purple
        NodeType.LOCATION.value: '#1abc9c',     # Teal
        NodeType.PATTERN.value: '#34495e',      # Dark gray
        NodeType.BANK.value: '#95a5a6',         # Light gray
    }
    
    # Size mapping by risk score
    def get_node_size(data: dict) -> float:
        risk = data.get('risk_score', 0)
        fraud = data.get('fraud_confirmed', False)
        base_size = 100
        if fraud:
            return base_size * 4
        return base_size + risk * 300
    
    node_colors = []
    node_sizes = []
    
    for node in subgraph.nodes():
        data = subgraph.nodes[node]
        node_type = data.get('node_type', 'unknown')
        node_colors.append(color_map.get(node_type, '#cccccc'))
        node_sizes.append(get_node_size(data))
    
    # Layout
    pos = nx.spring_layout(subgraph, k=2, iterations=50, seed=42)
    
    # Draw edges
    edge_colors = []
    for u, v, data in subgraph.edges(data=True):
        link_type = data.get('link_type', '')
        if link_type == EdgeType.CROSS_BANK.value:
            edge_colors.append('#e74c3c')
        else:
            edge_colors.append('#cccccc')
    
    nx.draw_networkx_edges(
        subgraph, pos,
        edge_color=edge_colors,
        alpha=0.5,
        arrows=True,
        arrowsize=10,
        ax=ax,
    )
    
    # Draw nodes
    nx.draw_networkx_nodes(
        subgraph, pos,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.8,
        ax=ax,
    )
    
    # Add labels for high-risk nodes only
    high_risk_labels = {
        node: node.split(':')[1][:8] if ':' in node else node[:8]
        for node in subgraph.nodes()
        if subgraph.nodes[node].get('risk_score', 0) >= 0.7
        or subgraph.nodes[node].get('fraud_confirmed', False)
    }
    
    nx.draw_networkx_labels(
        subgraph, pos,
        labels=high_risk_labels,
        font_size=8,
        font_weight='bold',
        ax=ax,
    )
    
    # Legend
    legend_patches = [
        mpatches.Patch(color=color, label=node_type.replace('_', ' ').title())
        for node_type, color in color_map.items()
    ]
    ax.legend(
        handles=legend_patches,
        loc='upper left',
        fontsize=10,
    )
    
    # Title
    stats = graph.get_statistics()
    ax.set_title(
        f"Cross-Institution Fraud Graph\n"
        f"Nodes: {stats['nodes']} | Edges: {stats['edges']} | "
        f"High-Risk: {stats['high_risk_entities']} | Confirmed Fraud: {stats['confirmed_fraud']}",
        fontsize=14,
        fontweight='bold',
    )
    
    ax.axis('off')
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logger.info("PNG rendered", path=str(output_path))


def render_html(graph: FraudGraph, output_path: Path) -> None:
    """Render interactive HTML visualization using vis.js."""
    
    data = graph.export_for_visualization()
    
    # Color mapping
    color_map = {
        'transaction': '#e74c3c',
        'card': '#3498db',
        'device': '#2ecc71',
        'merchant': '#f39c12',
        'ip_address': '#9b59b6',
        'location': '#1abc9c',
        'pattern': '#34495e',
        'bank': '#95a5a6',
    }
    
    # Prepare nodes for vis.js
    vis_nodes = []
    for node in data['nodes']:
        color = color_map.get(node['type'], '#cccccc')
        size = 10 + node['risk'] * 30
        
        if node['fraud']:
            border_color = '#c0392b'
            border_width = 3
        else:
            border_color = color
            border_width = 1
        
        vis_nodes.append({
            'id': node['id'],
            'label': node['id'].split(':')[1][:8] if ':' in node['id'] else node['id'][:8],
            'color': {
                'background': color,
                'border': border_color,
            },
            'borderWidth': border_width,
            'size': size,
            'title': f"Type: {node['type']}<br>Bank: {node['bank']}<br>Risk: {node['risk']:.2f}<br>Fraud: {node['fraud']}",
            'group': node['type'],
        })
    
    # Prepare edges for vis.js
    vis_edges = []
    for edge in data['edges']:
        vis_edges.append({
            'from': edge['source'],
            'to': edge['target'],
            'arrows': 'to',
            'color': {'color': '#cccccc', 'opacity': 0.5},
            'title': edge['type'],
        })
    
    html_template = f"""<!DOCTYPE html>
<html>
<head>
    <title>PayCrypt Fraud Graph</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background: #1a1a2e;
            color: #eee;
        }}
        #graph {{
            width: 100%;
            height: 80vh;
            border: 1px solid #333;
            border-radius: 8px;
            background: #16213e;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }}
        .stats {{
            display: flex;
            gap: 20px;
        }}
        .stat {{
            background: #0f3460;
            padding: 10px 20px;
            border-radius: 8px;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            color: #e94560;
        }}
        .stat-label {{
            font-size: 12px;
            color: #aaa;
        }}
        .legend {{
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            margin-top: 15px;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        .legend-color {{
            width: 15px;
            height: 15px;
            border-radius: 50%;
        }}
        .patterns {{
            margin-top: 20px;
            background: #0f3460;
            padding: 15px;
            border-radius: 8px;
        }}
        .pattern {{
            background: #1a1a2e;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
            border-left: 3px solid #e94560;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🔒 PayCrypt Cross-Institution Fraud Graph</h1>
        <div class="stats">
            <div class="stat">
                <div class="stat-value">{data['stats']['total_nodes']}</div>
                <div class="stat-label">Total Nodes</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['stats']['total_edges']}</div>
                <div class="stat-label">Connections</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['stats']['n_banks']}</div>
                <div class="stat-label">Banks</div>
            </div>
            <div class="stat">
                <div class="stat-value">{data['stats']['n_cross_bank_patterns']}</div>
                <div class="stat-label">Cross-Bank Patterns</div>
            </div>
        </div>
    </div>
    
    <div class="legend">
        <div class="legend-item"><div class="legend-color" style="background: #e74c3c"></div> Transaction</div>
        <div class="legend-item"><div class="legend-color" style="background: #3498db"></div> Card</div>
        <div class="legend-item"><div class="legend-color" style="background: #2ecc71"></div> Device</div>
        <div class="legend-item"><div class="legend-color" style="background: #f39c12"></div> Merchant</div>
        <div class="legend-item"><div class="legend-color" style="background: #9b59b6"></div> IP Address</div>
        <div class="legend-item"><div class="legend-color" style="background: #1abc9c"></div> Location</div>
    </div>
    
    <div id="graph"></div>
    
    <div class="patterns">
        <h3>Detected Cross-Bank Fraud Patterns</h3>
        {''.join(f'''
        <div class="pattern">
            <strong>{p['type'].replace('_', ' ').title()}</strong> (Risk: {p['risk']:.2f})<br>
            <small>Banks: {', '.join(p['banks'])} | Shared Entities: {len(p['entities'])}</small>
        </div>
        ''' for p in data['cross_bank_patterns']) if data['cross_bank_patterns'] else '<p>No cross-bank patterns detected yet.</p>'}
    </div>
    
    <script type="text/javascript">
        var nodes = new vis.DataSet({json.dumps(vis_nodes)});
        var edges = new vis.DataSet({json.dumps(vis_edges)});
        
        var container = document.getElementById('graph');
        var data = {{
            nodes: nodes,
            edges: edges
        }};
        
        var options = {{
            nodes: {{
                shape: 'dot',
                font: {{
                    color: '#eee',
                    size: 12
                }}
            }},
            edges: {{
                smooth: {{
                    type: 'continuous'
                }}
            }},
            physics: {{
                stabilization: {{
                    iterations: 100
                }},
                barnesHut: {{
                    gravitationalConstant: -2000,
                    springLength: 100
                }}
            }},
            interaction: {{
                hover: true,
                tooltipDelay: 100
            }}
        }};
        
        var network = new vis.Network(container, data, options);
        
        // Highlight fraud nodes
        network.on("click", function(params) {{
            if (params.nodes.length > 0) {{
                var nodeId = params.nodes[0];
                var connectedNodes = network.getConnectedNodes(nodeId);
                console.log("Connected to:", connectedNodes);
            }}
        }});
    </script>
</body>
</html>"""
    
    with open(output_path, 'w') as f:
        f.write(html_template)
    
    logger.info("HTML rendered", path=str(output_path))


def render_json(graph: FraudGraph, output_path: Path) -> None:
    """Export graph data as JSON."""
    data = graph.export_for_visualization()
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    
    logger.info("JSON exported", path=str(output_path))


def main():
    parser = argparse.ArgumentParser(
        description="Render cross-institution fraud graph visualization"
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs',
        help='Output directory for rendered files',
    )
    parser.add_argument(
        '--format',
        type=str,
        default='png,html,json',
        help='Output formats (comma-separated: png,html,json,graphml)',
    )
    parser.add_argument(
        '--transactions',
        type=int,
        default=200,
        help='Number of sample transactions to generate',
    )
    parser.add_argument(
        '--input-json',
        type=str,
        help='Load graph from existing JSON file instead of generating sample data',
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create graph
    graph = FraudGraph()
    
    if args.input_json:
        # Load from JSON (would need to implement)
        logger.info("Loading from JSON not yet implemented, generating sample data")
        generate_sample_data(graph, args.transactions)
    else:
        generate_sample_data(graph, args.transactions)
    
    # Detect cross-bank patterns
    patterns = graph.detect_cross_bank_patterns()
    logger.info(f"Detected {len(patterns)} cross-bank fraud patterns")
    
    # Print statistics
    stats = graph.get_statistics()
    print("\n" + "="*50)
    print("Fraud Graph Statistics")
    print("="*50)
    print(f"  Nodes: {stats['nodes']}")
    print(f"  Edges: {stats['edges']}")
    print(f"  Banks: {stats['banks']}")
    print(f"  High-Risk Entities: {stats['high_risk_entities']}")
    print(f"  Confirmed Fraud: {stats['confirmed_fraud']}")
    print(f"  Cross-Bank Patterns: {stats['cross_bank_patterns']}")
    print(f"\n  Node Types:")
    for node_type, count in stats['node_types'].items():
        if count > 0:
            print(f"    {node_type}: {count}")
    print("="*50 + "\n")
    
    # Render outputs
    formats = [f.strip() for f in args.format.split(',')]
    
    for fmt in formats:
        if fmt == 'png':
            render_matplotlib(graph, output_dir / 'fraud_graph.png')
        elif fmt == 'html':
            render_html(graph, output_dir / 'fraud_graph.html')
        elif fmt == 'json':
            render_json(graph, output_dir / 'fraud_graph.json')
        elif fmt == 'graphml':
            graph.export_graphml(str(output_dir / 'fraud_graph.graphml'))
    
    print(f"Outputs saved to: {output_dir}")


if __name__ == '__main__':
    main()
