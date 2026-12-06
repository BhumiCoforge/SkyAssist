"""Employee system: inheritance and POLYMORPHISM. Every employee type has its own monthly_pay()."""
import json
from abc import ABC, abstractmethod
from pathlib import Path


class Employee(ABC):
    def __init__(self, emp_id: int, name: str):
        self.emp_id, self.name = emp_id, name

    @abstractmethod
    def monthly_pay(self) -> float:
        """Each subclass decides how it is paid."""

    def describe(self) -> str:
        return f"{self.name} ({type(self).__name__}) earns {self.monthly_pay():,.2f} per month"


class Manager(Employee):
    def __init__(self, emp_id, name, salary: float, bonus: float = 0):
        super().__init__(emp_id, name)
        self.salary, self.bonus = salary, bonus

    def monthly_pay(self) -> float:
        return self.salary + self.bonus


class Developer(Employee):
    def __init__(self, emp_id, name, salary: float, overtime_hours: float = 0, overtime_rate: float = 500):
        super().__init__(emp_id, name)
        self.salary, self.overtime_hours, self.overtime_rate = salary, overtime_hours, overtime_rate

    def monthly_pay(self) -> float:
        return self.salary + self.overtime_hours * self.overtime_rate


class Intern(Employee):
    def __init__(self, emp_id, name, stipend: float):
        super().__init__(emp_id, name)
        self.stipend = stipend

    def monthly_pay(self) -> float:
        return self.stipend


def total_payroll(employees: list[Employee]) -> float:
    """Works for any mix of employee types: this is polymorphism."""
    return sum(e.monthly_pay() for e in employees)


def save_report(employees: list[Employee], path) -> None:
    rows = [dict(id=e.emp_id, name=e.name, type=type(e).__name__, pay=e.monthly_pay()) for e in employees]
    Path(path).write_text(json.dumps(rows, indent=2))
