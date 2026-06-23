"""
Discrete-event simulation engine with clock management.
"""

from typing import Optional, List, Dict, Any, Callable
from queue import PriorityQueue
from dataclasses import dataclass
import numpy as np

from .types import SimEvent, EventType
from .config import SimulationConfig


class SimulationClock:
    """Manages simulation time and synchronization."""
    
    def __init__(self, start_time_ms: float = 0.0, resolution_ms: float = 1.0):
        """
        Initialize simulation clock.
        
        Args:
            start_time_ms: Starting simulation time in milliseconds
            resolution_ms: Minimum time increment (1.0 = 1 ms precision)
        """
        self.current_time_ms = start_time_ms
        self.resolution_ms = resolution_ms
        self.paused = False
        self.pause_time_ms = 0.0
    
    def advance(self, delta_ms: float) -> None:
        """Advance clock by delta_ms."""
        if not self.paused:
            self.current_time_ms += delta_ms
    
    def now(self) -> float:
        """Get current simulation time."""
        return self.current_time_ms
    
    def pause(self) -> None:
        """Pause the clock."""
        self.paused = True
        self.pause_time_ms = self.current_time_ms
    
    def resume(self) -> None:
        """Resume the clock."""
        self.paused = False
    
    def reset(self, time_ms: float = 0.0) -> None:
        """Reset clock to specified time."""
        self.current_time_ms = time_ms
        self.paused = False


class EventQueue:
    """Priority queue for simulation events."""
    
    def __init__(self):
        """Initialize event queue."""
        self._queue: PriorityQueue[tuple] = PriorityQueue()
        self._event_count = 0
    
    def enqueue(self, event: SimEvent) -> None:
        """Add event to queue."""
        # Use counter to break ties and maintain FIFO order for same-time events
        self._queue.put((event.timestamp_ms, self._event_count, event))
        self._event_count += 1
    
    def dequeue(self) -> Optional[SimEvent]:
        """Remove and return next event."""
        if self._queue.empty():
            return None
        _, _, event = self._queue.get()
        return event
    
    def peek(self) -> Optional[SimEvent]:
        """View next event without removing."""
        if self._queue.empty():
            return None
        _, _, event = self._queue.queue[0]
        return event
    
    def is_empty(self) -> bool:
        """Check if queue is empty."""
        return self._queue.empty()
    
    def size(self) -> int:
        """Get queue size."""
        return self._queue.qsize()


class EventLogger:
    """Logs and manages simulation events."""
    
    def __init__(self, max_events: int = 1000000):
        """Initialize event logger."""
        self.events: List[SimEvent] = []
        self.max_events = max_events
    
    def log_event(self, event: SimEvent) -> None:
        """Log an event."""
        if len(self.events) < self.max_events:
            self.events.append(event)
    
    def get_events_of_type(self, event_type: EventType) -> List[SimEvent]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.event_type == event_type]
    
    def get_events_for_task(self, task_id: str) -> List[SimEvent]:
        """Get all events related to a specific task."""
        return [e for e in self.events if e.task_id == task_id]
    
    def get_events_for_node(self, node_id: str) -> List[SimEvent]:
        """Get all events related to a specific node."""
        return [e for e in self.events if e.node_id == node_id]
    
    def export_to_dict(self) -> List[Dict[str, Any]]:
        """Export events as list of dictionaries."""
        return [
            {
                "timestamp_ms": e.timestamp_ms,
                "event_type": e.event_type.value,
                "node_id": e.node_id,
                "task_id": e.task_id,
                "payload": e.payload,
            }
            for e in self.events
        ]


class EdgeSimulator:
    """
    Main discrete-event simulation engine for edge computing.
    """
    
    def __init__(self, config: SimulationConfig, random_seed: int = 42):
        """
        Initialize the Edge Computing Simulator.
        
        Args:
            config: Simulation configuration
            random_seed: Random number generator seed
        """
        self.config = config
        self.random_seed = random_seed
        self.rng = np.random.RandomState(random_seed)
        
        # Core simulation infrastructure
        self.clock = SimulationClock(start_time_ms=0.0, resolution_ms=config.time_resolution_ms)
        self.event_queue = EventQueue()
        self.event_logger = EventLogger()
        
        # Will be initialized by subclasses
        self.topology = None
        self.scheduler = None
        self.task_generator = None
        self.model_registry = None
        self.metrics_collector = None
        
        # Simulation state
        self.is_running = False
        self.current_trial = 0
        
        # Event handlers mapping
        self.event_handlers: Dict[EventType, Callable] = {}
    
    def register_event_handler(
        self,
        event_type: EventType,
        handler: Callable[[SimEvent], None]
    ) -> None:
        """Register a handler for a specific event type."""
        self.event_handlers[event_type] = handler
    
    def trigger_event(self, event: SimEvent) -> None:
        """Trigger an event and call its handler."""
        self.event_logger.log_event(event)
        
        if event.event_type in self.event_handlers:
            handler = self.event_handlers[event.event_type]
            handler(event)
    
    def schedule_event(
        self,
        delay_ms: float,
        event_type: EventType,
        node_id: Optional[str] = None,
        task_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Schedule an event for future execution."""
        event = SimEvent(
            timestamp_ms=self.clock.now() + delay_ms,
            event_type=event_type,
            node_id=node_id,
            task_id=task_id,
            payload=payload,
        )
        self.event_queue.enqueue(event)
    
    def step(self) -> Optional[SimEvent]:
        """
        Execute one simulation step: get next event and process it.
        
        Returns:
            The event that was processed, or None if simulation ended
        """
        if self.event_queue.is_empty():
            return None
        
        event = self.event_queue.dequeue()
        
        # Advance clock to event time
        self.clock.current_time_ms = event.timestamp_ms
        
        # Trigger event handlers
        self.trigger_event(event)
        
        return event
    
    def run(self, duration_ms: Optional[float] = None) -> Dict[str, Any]:
        """
        Run the simulation.
        
        Args:
            duration_ms: Simulation duration (uses config if not provided)
        
        Returns:
            Simulation report with metrics
        """
        if duration_ms is None:
            duration_ms = self.config.duration_ms
        
        self.is_running = True
        events_processed = 0
        
        try:
            while self.is_running and self.clock.now() < duration_ms:
                event = self.step()
                
                if event is None:
                    break
                
                events_processed += 1
        
        except Exception as e:
            print(f"Simulation error: {e}")
            raise
        
        finally:
            self.is_running = False
        
        # Generate report
        report = self.generate_report()
        report["events_processed"] = events_processed
        
        return report
    
    def stop(self) -> None:
        """Stop the running simulation."""
        self.is_running = False
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate simulation report."""
        return {
            "total_time_ms": self.clock.now(),
            "total_events": len(self.event_logger.events),
            "config": self.config.dict(),
        }
    
    def reset(self) -> None:
        """Reset simulator to initial state."""
        self.clock.reset()
        self.event_queue = EventQueue()
        self.event_logger = EventLogger()
        self.is_running = False
