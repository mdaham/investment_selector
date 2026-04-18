from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from stock_picker.tools.custom_tool import (
    get_stock_price,
    verify_ticker,
    validate_news_url,
)
from crewai_tools import SerperDevTool


@CrewBase
class StockPicker():
    """StockPicker crew"""
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def stock_finder_agent(self) -> Agent:
        return Agent(
            config=self.agents_config["stock_finder_agent"],
            verbose=True,
            tools=[
                verify_ticker,
                get_stock_price,
                validate_news_url,
                SerperDevTool(),
            ],
            max_iter=40,
        )

    @task
    def task_find_trending_stocks(self) -> Task:
        return Task(
            config=self.tasks_config["task_find_trending_stocks"],
            output_file="output/trending_companies.json"
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[self.stock_finder_agent()],
            tasks=[self.task_find_trending_stocks()],
            process=Process.sequential,
            verbose=True,
        )