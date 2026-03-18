"""
============================================================
  IoT Network Anomaly Detection System
  Phase 1: IoT Traffic Simulator
  Author: Built for Harishvidyarth N
  Stack: Python, Pandas, NumPy
============================================================

Usage:
    python iot_simulator.py
============================================================
"""

import os
import sys
import random
import time
import csv
import json
import math
from datetime import datetime
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


DEVICE_PROFILES = {
    "temp_sensor": {
        "protocol": "MQTT",
        "port": 1883,
        "packet_size_range": (40, 80),
        "interval_range": (2, 4),
        "burst_range": (1, 2),
    },
    "smart_camera": {
        "protocol": "HTTP",
        "port": 80,
        "packet_size_range": (1200, 4096),
        "interval_range": (0.5, 2),
        "burst_range": (3, 10),
    },
    "smart_bulb": {
        "protocol": "MQTT",
        "port": 1883,
        "packet_size_range": (30, 60),
        "interval_range": (10, 30),
        "burst_range": (1, 1),
    },
    "motion_sensor": {
        "protocol": "HTTP",
        "port": 80,
        "packet_size_range": (100, 300),
        "interval_range": (5, 15),
        "burst_range": (1, 3),
    },
}


ATTACK_PROFILES = {
    "ddos_flood": {
        "protocol": "HTTP",
        "port": 80,
        "packet_size_range": (64, 1500),
        "interval_range": (0.001, 0.01),
        "burst_range": (100, 500),
        "severity": "CRITICAL",
    },
    "port_scan": {
        "protocol": "TCP",
        "port": "random",
        "packet_size_range": (40, 64),
        "interval_range": (0.1, 0.5),
        "burst_range": (1, 5),
        "severity": "HIGH",
    },
    "data_exfil": {
        "protocol": "HTTP",
        "port": 443,
        "packet_size_range": (5000, 15000),
        "interval_range": (2, 8),
        "burst_range": (5, 15),
        "severity": "HIGH",
    },
    "brute_force": {
        "protocol": "TCP",
        "port": 22,
        "packet_size_range": (40, 100),
        "interval_range": (0.01, 0.1),
        "burst_range": (10, 50),
        "severity": "MEDIUM",
    },
    "c2_beacon": {
        "protocol": "TCP",
        "port": 4444,
        "packet_size_range": (50, 200),
        "interval_range": (25, 35),
        "burst_range": (1, 3),
        "severity": "HIGH",
    },
}


def random_ip():
    return f"192.168.1.{random.randint(2, 254)}"


def random_mac():
    return ":".join(f"{random.randint(0, 255):02x}" for _ in range(6))


class IoTNetworkSimulator:
    def __init__(self, output_file=None, attack_probability=0.15):
        if output_file is None:
            output_file = os.path.join(SCRIPT_DIR, "data", "network_traffic.csv")
        self.output_file = output_file
        self.attack_probability = attack_probability
        self.records = []
        self.devices = list(DEVICE_PROFILES.keys())
        self.attacks = list(ATTACK_PROFILES.keys())

    def generate(self, num_events=1000):
        self.records = []
        device_macs = {d: random_mac() for d in self.devices}
        
        for i in range(num_events):
            is_attack = random.random() < self.attack_probability
            
            if is_attack:
                attack_type = random.choice(self.attacks)
                profile = ATTACK_PROFILES[attack_type]
                device_name = "attacker"
                src_mac = random_mac()
                src_ip = random_ip()
                dst_ip = random.choice(["10.0.0.1", "8.8.8.8", "172.16.0.1"])
            else:
                device_name = random.choice(self.devices)
                profile = DEVICE_PROFILES[device_name]
                src_mac = device_macs[device_name]
                src_ip = random_ip()
                dst_ip = random.choice(["192.168.1.1", "8.8.8.8", "172.16.0.1"])
            
            packet_size = random.randint(*profile["packet_size_range"])
            interval = random.uniform(*profile["interval_range"])
            burst_count = random.randint(*profile["burst_range"])
            
            if profile.get("port") == "random":
                dest_port = random.randint(1, 65535)
            else:
                dest_port = profile["port"]
            
            byte_rate = packet_size * burst_count / max(interval, 0.001)
            packet_rate = burst_count / max(interval, 0.001)
            
            record = {
                "timestamp": datetime.now().isoformat(),
                "sim_time_sec": i,
                "device_name": device_name,
                "src_mac": src_mac,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "protocol": profile["protocol"],
                "dest_port": dest_port,
                "packet_size_bytes": packet_size,
                "burst_count": burst_count,
                "interval_sec": interval,
                "byte_rate": byte_rate,
                "packet_rate": packet_rate,
                "flow_duration_sec": interval * burst_count,
                "avg_packet_size": packet_size,
                "port_entropy": random.uniform(0, 1),
                "is_external_dst": 1 if dst_ip.startswith(("8.", "10.", "172.", "192.168")) else 0,
                "label": "ATTACK" if is_attack else "NORMAL",
                "attack_type": attack_type if is_attack else "none",
                "severity": profile.get("severity", "NONE"),
            }
            self.records.append(record)
        
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        with open(self.output_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)
        
        print(f"  Saved {len(self.records)} records to {self.output_file}")
        return self.records


class StreamingSimulator:
    def __init__(self, attack_probability=0.15):
        self.attack_probability = attack_probability
        self.devices = list(DEVICE_PROFILES.keys())
        self.attacks = list(ATTACK_PROFILES.keys())
        self.device_macs = {d: random_mac() for d in self.devices}
        self.event_count = 0

    def stream(self, delay_factor=1.0):
        while True:
            is_attack = random.random() < self.attack_probability
            
            if is_attack:
                attack_type = random.choice(self.attacks)
                profile = ATTACK_PROFILES[attack_type]
                device_name = "attacker"
                src_mac = random_mac()
                src_ip = random_ip()
                dst_ip = random.choice(["10.0.0.1", "8.8.8.8", "172.16.0.1"])
            else:
                device_name = random.choice(self.devices)
                profile = DEVICE_PROFILES[device_name]
                src_mac = self.device_macs[device_name]
                src_ip = random_ip()
                dst_ip = random.choice(["192.168.1.1", "8.8.8.8", "172.16.0.1"])
            
            packet_size = random.randint(*profile["packet_size_range"])
            interval = random.uniform(*profile["interval_range"])
            burst_count = random.randint(*profile["burst_range"])
            
            if profile.get("port") == "random":
                dest_port = random.randint(1, 65535)
            else:
                dest_port = profile["port"]
            
            byte_rate = packet_size * burst_count / max(interval, 0.001)
            packet_rate = burst_count / max(interval, 0.001)
            
            record = {
                "timestamp": datetime.now().isoformat(),
                "sim_time_sec": self.event_count,
                "device_name": device_name,
                "src_mac": src_mac,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "protocol": profile["protocol"],
                "dest_port": dest_port,
                "packet_size_bytes": packet_size,
                "burst_count": burst_count,
                "interval_sec": interval,
                "byte_rate": byte_rate,
                "packet_rate": packet_rate,
                "flow_duration_sec": interval * burst_count,
                "avg_packet_size": packet_size,
                "port_entropy": random.uniform(0, 1),
                "is_external_dst": 1 if dst_ip.startswith(("8.", "10.", "172.", "192.168")) else 0,
                "label": "ATTACK" if is_attack else "NORMAL",
                "attack_type": attack_type if is_attack else "none",
                "severity": profile.get("severity", "NONE"),
            }
            
            self.event_count += 1
            yield record
            
            if delay_factor > 0:
                time.sleep(interval * delay_factor)


if __name__ == "__main__":
    print("\n[1/2] Generating TRAINING dataset...")
    sim_train = IoTNetworkSimulator(
        output_file=os.path.join(SCRIPT_DIR, "data", "train_traffic.csv"),
        attack_probability=0.08
    )
    sim_train.generate(num_events=3000)

    print("\n[2/2] Generating TEST dataset...")
    sim_test = IoTNetworkSimulator(
        output_file=os.path.join(SCRIPT_DIR, "data", "test_traffic.csv"),
        attack_probability=0.25
    )
    sim_test.generate(num_events=1000)

    print("\nDone! Run: python anomaly_engine.py")
