DESIGN_PATTERNS = [
    "Abstract Factory", "Builder", "Factory Method", "Prototype", "Singleton",
    "Adapter", "Bridge", "Composite", "Decorator", "Facade", "Flyweight", "Proxy",
    "Chain of Responsibility", "Command", "Interpreter", "Iterator", "Mediator",
    "Memento", "Observer", "State", "Strategy", "Template Method", "Visitor"
]

PATTERN_DEFINITIONS = {
    "Singleton": "Ensures a class has only one instance and provides global access to it.",
    "Factory Method": "Creates objects without exposing instantiation logic to client, using subclasses.",
    "Abstract Factory": "Provides interface for creating families of related objects without specifying concrete classes.",
    "Builder": "Constructs complex objects step by step, separating construction from representation.",
    "Prototype": "Creates new objects by cloning existing instance.",
    "Adapter": "Converts interface of a class into another interface clients expect.",
    "Bridge": "Decouples abstraction from implementation so both can vary independently.",
    "Composite": "Composes objects into tree structures to represent part-whole hierarchies.",
    "Decorator": "Adds new functionality to object dynamically without altering structure.",
    "Facade": "Provides simplified interface to complex subsystem.",
    "Flyweight": "Uses sharing to support large numbers of fine-grained objects efficiently.",
    "Proxy": "Provides placeholder for another object to control access.",
    "Observer": "Defines subscription mechanism to notify multiple objects about events.",
    "Strategy": "Defines family of algorithms, encapsulates each one, makes them interchangeable.",
    "Command": "Encapsulates request as object, allowing parameterization and queuing.",
    "State": "Allows object to alter behavior when its internal state changes.",
    "Template Method": "Defines skeleton of algorithm in base class, letting subclasses override steps.",
    "Chain of Responsibility": "Passes request along chain of handlers until one handles it.",
    "Mediator": "Defines object that encapsulates how set of objects interact.",
    "Iterator": "Provides way to access elements of aggregate sequentially without exposing underlying representation.",
    "Memento": "Captures and restores object's internal state without violating encapsulation.",
    "Visitor": "Represents operation to be performed on elements of object structure.",
    "Interpreter": "Defines representation for grammar and interpreter to interpret sentences.",
}

def get_pattern_info(pattern_name: str) -> str:
    return PATTERN_DEFINITIONS.get(pattern_name, "Design pattern for modular, maintainable code.")
