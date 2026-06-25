"""
Synthetic data generator for IT infrastructure simulation
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class DataGenerator:
    def __init__(self, num_servers=5, days=3):
        self.num_servers = num_servers
        self.days = days
        self.interval_minutes = 5
        
    def generate_workload_pattern(self, timestamp):
        """Generate realistic workload patterns"""
        hour = timestamp.hour
        day_of_week = timestamp.weekday()
        
        # Base pattern: higher during business hours
        if 8 <= hour <= 18:
            base = 60 + 30 * np.sin((hour - 8) / 10 * np.pi)
        else:
            base = 20 + 10 * np.random.random()
            
        # Weekend reduction
        if day_of_week >= 5:
            base *= 0.5
            
        # Random variation
        noise = np.random.normal(0, 10)
        return max(5, base + noise)
    
    def generate_power_consumption(self, cpu_util, memory_util, temp):
        """Calculate power consumption based on utilization"""
        # Power scales with CPU utilization
        base_power = 50 + cpu_util * 1.5
        # Memory effect
        memory_power = memory_util * 0.3
        # Temperature effect (cooling cost)
        temp_penalty = max(0, (temp - 25) * 2)
        
        return base_power + memory_power + temp_penalty
    
    def generate_dataset(self):
        """Generate complete dataset"""
        start_time = datetime(2024, 1, 1, 0, 0, 0)
        intervals = self.days * 24 * (60 // self.interval_minutes)
        
        data = []
        
        for i in range(intervals):
            timestamp = start_time + timedelta(minutes=i * self.interval_minutes)
            
            for server_id in range(self.num_servers):
                # Generate metrics
                cpu_util = self.generate_workload_pattern(timestamp)
                memory_util = 30 + 40 * np.random.random()
                disk_io = 10 + 20 * np.random.random()
                network_throughput = 50 + 100 * np.random.random()
                temp = 22 + 3 * np.random.random() + cpu_util * 0.05
                
                # Calculate power
                power = self.generate_power_consumption(cpu_util, memory_util, temp)
                
                data.append({
                    'timestamp': timestamp,
                    'server_id': server_id,
                    'cpu_utilization': cpu_util,
                    'memory_usage': memory_util,
                    'disk_io': disk_io,
                    'network_throughput': network_throughput,
                    'temperature': temp,
                    'power_consumption': power
                })
                
        return pd.DataFrame(data)

    def generate_google_style_dataset(self):
        """Generate dataset similar to Google Cluster Trace"""
        df = self.generate_dataset()
        
        # Add additional features found in Google dataset
        df['job_id'] = np.random.randint(1, 100, len(df))
        df['task_id'] = np.random.randint(1, 50, len(df))
        df['resource_type'] = np.random.choice(['cpu', 'memory', 'disk'], len(df))
        df['priority'] = np.random.choice([0, 1, 2], len(df), p=[0.6, 0.3, 0.1])
        
        return df