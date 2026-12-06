"""Student system: classes, dictionaries, exceptions, JSON files."""
import json
from pathlib import Path


class StudentError(Exception):
    pass


class Student:
    def __init__(self, roll_no: int, name: str):
        self.roll_no, self.name = roll_no, name
        self.marks: dict[str, float] = {}

    def add_mark(self, subject: str, mark: float) -> None:
        if not 0 <= mark <= 100:
            raise StudentError("Marks must be between 0 and 100")
        self.marks[subject] = mark

    def average(self) -> float:
        return round(sum(self.marks.values()) / len(self.marks), 2) if self.marks else 0.0

    def grade(self) -> str:
        avg = self.average()
        return "A" if avg >= 80 else "B" if avg >= 60 else "C" if avg >= 40 else "F"

    def to_dict(self) -> dict:
        return dict(roll_no=self.roll_no, name=self.name, marks=self.marks)


class StudentRegister:
    def __init__(self):
        self.students: dict[int, Student] = {}

    def add(self, student: Student) -> None:
        if student.roll_no in self.students:
            raise StudentError(f"Roll number {student.roll_no} already exists")
        self.students[student.roll_no] = student

    def get(self, roll_no: int) -> Student:
        try:
            return self.students[roll_no]
        except KeyError:
            raise StudentError(f"No student with roll number {roll_no}")

    def topper(self) -> Student:
        if not self.students:
            raise StudentError("No students yet")
        return max(self.students.values(), key=lambda s: s.average())

    def save(self, path) -> None:
        Path(path).write_text(json.dumps([s.to_dict() for s in self.students.values()], indent=2))

    @classmethod
    def load(cls, path) -> "StudentRegister":
        reg = cls()
        for row in json.loads(Path(path).read_text()):
            s = Student(row["roll_no"], row["name"])
            s.marks = row["marks"]
            reg.add(s)
        return reg
