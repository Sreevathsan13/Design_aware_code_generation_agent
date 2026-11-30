"""
Main entry point for Design Aware Agent - CLI mode
"""
from agent.graph import build_graph
import sys

def main():
    if len(sys.argv) > 1:
        requirement = " ".join(sys.argv[1:])
    else:
        requirement = input("Enter your requirement: ").strip()
    
    if not requirement:
        from agent.diagnostics import get_logger
        get_logger("CLI").error("No requirement provided")
        return
    
    graph = build_graph()
    result = graph.invoke({"requirement": requirement, "logs": []})
    
    from agent.diagnostics import get_logger
    accepted = result.get('evaluation_structured', {}).get('final_accepted') is True
    get_logger('CLI').info('Pipeline complete | final_accepted=%s', accepted)

if __name__ == "__main__":
    main()
