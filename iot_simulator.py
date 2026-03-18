"""
============================================================
  IoT Network Anomaly Detection System
  Phase 1: IoT Traffic Simulator
  Author: Built for Harishvidyarth N
  Stack: Python, Pandas, NumPy
============================================================

Simulates realistic IoT device network traffic (no hardware needed).
Generates both NORMAL and ATTACK traffic patterns for 4 device types.
Output: CSV stream ready for Phase 2 (Feature Extraction).
"""

import random
import time
import csv
import os
import json
from datetime import datetime
import math

# ─────────────────────────────────────────────
#  DEVICE PROFILES — realistic IoT behavior
# ─────────────────────────────────────────────

DEVICE_PROFILES = {
    "temp_sensor": {
        "mac": "AA:BB:CC:01:00:01",
        "protocol": "MQTT",
        "normal": {
            "interval_sec": (2, 4),          # how often it sends
            "packet_size_bytes": (40, 80),   # tiny telemetry packets
            "burst_count": (1, 2),           # packets per event
            "dest_port": 1883,               # MQTT broker port
        },
        "description": "Temperature/humidity sensor, very regular traffic"
    },
    "smart_camera": {
        "mac": "AA:BB:CC:02:00:02",
        "protocol": "HTTP",
        "normal": {
            "interval_sec": (0.5, 2),
            "packet_size_bytes": (1200, 4096),  # video frames = large
            "burst_count": (5, 15),
            "dest_port": 8080,
        },
        "description": "IP camera, bursty large payloads at intervals"
    },
    "smart_bulb": {
        "mac": "AA:BB:CC:03:00:03",
        "protocol": "MQTT",
        "normal": {
            "interval_sec": (10, 30),         # rarely sends data
            "packet_size_bytes": (20, 50),
            "burst_count": (1, 1),
            "dest_port": 1883,
        },
        "description": "Smart bulb, very infrequent tiny commands"
    },
    "motion_sensor": {
        "mac": "AA:BB:CC:04:00:04",
        "protocol": "HTTP",
        "normal": {
            "interval_sec": (0.1, 60),        # event-driven, unpredictable
            "packet_size_bytes": (60, 120),
            "burst_count": (1, 3),
            "dest_port": 443,
        },
        "description": "Motion sensor, event-driven irregular traffic"
    },
}

# ─────────────────────────────────────────────
#  ATTACK PROFILES — common IoT attack patterns
# ─────────────────────────────────────────────

ATTACK_PROFILES = {
    "ddos_flood": {
        "label": "DDoS Flood",
        "interval_sec": (0.001, 0.01),      # thousands of packets/sec
        "packet_size_bytes": (512, 1500),
        "burst_count": (50, 200),
        "dest_port": 80,
        "severity": "CRITICAL",
    },
    "port_scan": {
        "label": "Port Scan",
        "interval_sec": (0.05, 0.2),
        "packet_size_bytes": (40, 80),
        "burst_count": (1, 2),
        "dest_port": None,                  # None = random port (scanning)
        "severity": "HIGH",
    },
    "data_exfil": {
        "label": "Data Exfiltration",
        "interval_sec": (0.5, 2),
        "packet_size_bytes": (3000, 8000),  # large unusual payloads
        "burst_count": (3, 8),
        "dest_port": 443,
        "severity": "HIGH",
    },
    "brute_force": {
        "label": "Brute Force Login",
        "interval_sec": (0.1, 0.5),
        "packet_size_bytes": (200, 400),
        "burst_count": (10, 30),
        "dest_port": 22,                    # SSH
        "severity": "MEDIUM",
    },
    "c2_beacon": {
        "label": "C2 Beacon",
        "interval_sec": (25, 35),           # regular beaconing (hard to spot!)
        "packet_size_bytes": (80, 150),
        "burst_count": (1, 2),
        "dest_port": 4444,
        "severity": "HIGH",
    },
}

# ─────────────────────────────────────────────
#  IP ADDRESS GENERATOR
# ─────────────────────────────────────────────

INTERNAL_IPS = [f"192.168.1.{i}" for i in range(10, 30)]
EXTERNAL_IPS = [f"45.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}" for _ in range(20)]
SUSPICIOUS_IPS = [f"10.0.{random.randint(0,5)}.{random.randint(1,254)}" for _ in range(5)]

# ─────────────────────────────────────────────
#  PACKET RECORD BUILDER
# ─────────────────────────────────────────────

def build_packet(device_name, device_profile, is_attack=False, attack_type=None, sim_time=0):
    """
    Builds a single simulated network packet as a structured dict.
    Each packet = one row in our dataset.
    """
    now = datetime.now()
    src_ip = random.choice(INTERNAL_IPS)
    mac = device_profile["mac"]
    protocol = device_profile["protocol"]

    if is_attack and attack_type:
        profile = ATTACK_PROFILES[attack_type]
        size = random.randint(*profile["packet_size_bytes"])
        burst = random.randint(*profile["burst_count"])
        dest_port = profile["dest_port"] if profile["dest_port"] else random.randint(1, 65535)
        dest_ip = random.choice(EXTERNAL_IPS + SUSPICIOUS_IPS)
        label = "ATTACK"
        attack_label = profile["label"]
        severity = profile["severity"]
        interval = random.uniform(*profile["interval_sec"])
    else:
        profile = device_profile["normal"]
        size = random.randint(*profile["packet_size_bytes"])
        burst = random.randint(*profile["burst_count"])
        dest_port = profile["dest_port"]
        dest_ip = random.choice(INTERNAL_IPS[:5])  # normal = talks to local servers
        label = "NORMAL"
        attack_label = "none"
        severity = "NONE"
        interval = random.uniform(*profile["interval_sec"])

    # Add realistic jitter noise to packet sizes
    size = max(20, int(size + random.gauss(0, size * 0.05)))

    # Compute flow-level features (what our ML model will use)
    byte_rate = size * burst / max(interval, 0.001)
    packet_rate = burst / max(interval, 0.001)

    return {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "sim_time_sec": round(sim_time, 3),
        "device_name": device_name,
        "src_mac": mac,
        "src_ip": src_ip,
        "dst_ip": dest_ip,
        "protocol": protocol,
        "dest_port": dest_port,
        "packet_size_bytes": size,
        "burst_count": burst,
        "interval_sec": round(interval, 4),
        # ── Extracted features for ML (Phase 2 uses these) ──
        "byte_rate": round(byte_rate, 2),
        "packet_rate": round(packet_rate, 2),
        "flow_duration_sec": round(interval * burst, 4),
        "avg_packet_size": size,
        "port_entropy": round(_port_entropy(dest_port), 4),
        "is_external_dst": int(dest_ip not in INTERNAL_IPS),
        # ── Labels (ground truth for evaluation) ──
        "label": label,
        "attack_type": attack_label,
        "severity": severity,
    }

def _port_entropy(port):
    """
    Proxy for 'how suspicious is this port?'
    Well-known ports (< 1024) get low entropy, random high ports get high entropy.
    Useful feature for port scan detection.
    """
    if port < 1024:
        return 0.1
    elif port < 8080:
        return 0.4 + (port / 65535) * 0.3
    else:
        return 0.7 + (port / 65535) * 0.3

# ─────────────────────────────────────────────
#  SIMULATION ENGINE
# ─────────────────────────────────────────────

class IoTNetworkSimulator:
    def __init__(self, output_file="network_traffic.csv", attack_probability=0.15):
        """
        attack_probability: 0.0 = all normal traffic, 1.0 = all attacks.
        0.15 = 15% of traffic events are attacks (realistic ratio).
        """
        self.output_file = output_file
        self.attack_probability = attack_probability
        self.total_packets = 0
        self.attack_packets = 0
        self.normal_packets = 0
        self.sim_time = 0.0
        self.records = []

        print("=" * 60)
        print("  IoT Network Anomaly Detection — Traffic Simulator")
        print("=" * 60)
        print(f"  Devices:          {len(DEVICE_PROFILES)}")
        print(f"  Attack types:     {len(ATTACK_PROFILES)}")
        print(f"  Attack rate:      {int(attack_probability * 100)}%")
        print(f"  Output file:      {output_file}")
        print("=" * 60)

    def generate(self, num_events=2000, save_csv=True, verbose=True):
        """
        Main generation loop.
        num_events = total traffic events to simulate.
        Each event can produce multiple packets (burst_count).
        """
        device_names = list(DEVICE_PROFILES.keys())
        attack_names = list(ATTACK_PROFILES.keys())

        print(f"\n  Generating {num_events} traffic events...\n")

        for i in range(num_events):
            # Pick a device at random (weighted — cameras generate more events)
            device_name = random.choices(
                device_names,
                weights=[1, 3, 0.5, 2],  # camera & motion sensor more active
                k=1
            )[0]
            device = DEVICE_PROFILES[device_name]

            # Decide: normal or attack?
            is_attack = random.random() < self.attack_probability
            attack_type = random.choice(attack_names) if is_attack else None

            # Build packet record
            record = build_packet(
                device_name=device_name,
                device_profile=device,
                is_attack=is_attack,
                attack_type=attack_type,
                sim_time=self.sim_time,
            )

            self.records.append(record)
            self.total_packets += record["burst_count"]
            self.sim_time += record["interval_sec"]

            if is_attack:
                self.attack_packets += record["burst_count"]
            else:
                self.normal_packets += record["burst_count"]

            # Progress indicator
            if verbose and (i + 1) % 500 == 0:
                pct = ((i + 1) / num_events) * 100
                bar = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
                print(f"  [{bar}] {pct:.0f}%  Events: {i+1}/{num_events}  Packets: {self.total_packets}")

        if save_csv:
            self._save_csv()

        self._print_summary()
        return self.records

    def _save_csv(self):
        """Write all records to CSV."""
        if not self.records:
            return
        fieldnames = list(self.records[0].keys())
        with open(self.output_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)
        print(f"\n  ✓ Saved {len(self.records)} records → {self.output_file}")

    def _print_summary(self):
        total = self.normal_packets + self.attack_packets
        print("\n" + "=" * 60)
        print("  SIMULATION SUMMARY")
        print("=" * 60)
        print(f"  Total events:     {len(self.records)}")
        print(f"  Total packets:    {self.total_packets}")
        print(f"  Normal packets:   {self.normal_packets}  ({100*self.normal_packets//max(total,1)}%)")
        print(f"  Attack packets:   {self.attack_packets}  ({100*self.attack_packets//max(total,1)}%)")
        print(f"  Sim duration:     {self.sim_time:.1f} sec (simulated)")

        # Per-attack breakdown
        attack_counts = {}
        for r in self.records:
            if r["attack_type"] != "none":
                attack_counts[r["attack_type"]] = attack_counts.get(r["attack_type"], 0) + 1
        if attack_counts:
            print("\n  Attack breakdown:")
            for atype, count in sorted(attack_counts.items(), key=lambda x: -x[1]):
                print(f"    {atype:<20} {count} events")
        print("=" * 60)

    def get_dataframe(self):
        """Returns records as a pandas DataFrame (for Phase 2)."""
        try:
            import pandas as pd
            return pd.DataFrame(self.records)
        except ImportError:
            print("  Pandas not found. Install with: pip install pandas")
            return None


# ─────────────────────────────────────────────
#  STREAMING MODE (simulates real-time feed)
# ─────────────────────────────────────────────

class StreamingSimulator:
    """
    Yields one packet record at a time in near-real-time.
    Used by Phase 3 (AI engine) to process events as they arrive.
    """
    def __init__(self, attack_probability=0.15):
        self.attack_probability = attack_probability
        self.sim_time = 0.0
        self.device_names = list(DEVICE_PROFILES.keys())
        self.attack_names = list(ATTACK_PROFILES.keys())

    def stream(self, delay_factor=0.01):
        """
        Generator — yields one packet at a time.
        delay_factor: 0.01 = 100x faster than real time (for demo).
        Set to 1.0 for true real-time simulation.
        """
        while True:
            device_name = random.choices(
                self.device_names,
                weights=[1, 3, 0.5, 2],
                k=1
            )[0]
            device = DEVICE_PROFILES[device_name]

            is_attack = random.random() < self.attack_probability
            attack_type = random.choice(self.attack_names) if is_attack else None

            record = build_packet(
                device_name=device_name,
                device_profile=device,
                is_attack=is_attack,
                attack_type=attack_type,
                sim_time=self.sim_time,
            )
            self.sim_time += record["interval_sec"]

            sleep_time = record["interval_sec"] * delay_factor
            time.sleep(min(sleep_time, 0.1))  # cap sleep for demo

            yield record


# ─────────────────────────────────────────────
#  MAIN — run standalone to generate dataset
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Generate a training dataset (large, balanced)
    print("\n[1/2] Generating TRAINING dataset (normal-heavy)...")
    sim_train = IoTNetworkSimulator(
        output_file="data/train_traffic.csv",
        attack_probability=0.08   # 8% attacks for training baseline
    )
    os.makedirs("data", exist_ok=True)
    sim_train.generate(num_events=3000)

    print("\n[2/2] Generating TEST dataset (more attacks)...")
    sim_test = IoTNetworkSimulator(
        output_file="data/test_traffic.csv",
        attack_probability=0.25   # 25% attacks to properly test detection
    )
    sim_test.generate(num_events=1000)

    print("\n  All done! Next step: run feature_extractor.py (Phase 2)")
