"""Проверка формата сдачи финального проекта.

Запуск из корня репозитория:
    python .github/actions/check-project/check_project.py {registration|checkpoint2|final}

Этапы накопительные: checkpoint2 включает registration, final включает checkpoint2.
Скрипт проверяет только наличие и формат файлов; содержание оценивает куратор.
Код возврата 0 — этап пройден, 1 — нет.
"""
import json
import os
import re
import sys
from pathlib import Path

# Корень репозитория: в GitHub Actions — GITHUB_WORKSPACE, при локальном запуске — текущая папка
ROOT = Path(os.environ.get("GITHUB_WORKSPACE") or Path.cwd()).resolve()
PLACEHOLDER = "ЗАПОЛНИТЕ"

# Фамилии преподавателей-практиков курса (столбец «Преподаватель-практик» и поле «Куратор»)
PRACTITIONERS = ("Поляк", "Шаврин", "Сениченкова")

TEAM_FIELDS = (
    "Название",
    "Направление",
    "Описание",
    "Датасет",
    "Ссылка на данные",
    "Целевая метрика",
    "Почему эта метрика",
    "Куратор",
)
TEAM_SIZE = (3, 5)
TITLE_MAX = 60

README_SECTIONS = (
    "Описание",
    "Данные",
    "Структура репозитория",
    "Запуск",
    "Результаты",
    "Использование LLM-ассистентов",
    "Команда",
)
BASELINE_SPLITS = ("validation", "cv", "test")

# Кириллические буквы, похожие на латинские, в обозначении варианта направления
LOOKALIKES = str.maketrans("АВСДЕ", "ABCDE")
DIRECTION_RE = re.compile(r"^2\.1$|^2\.2\s*[A-D]$|^2\.3\s*[A-E]$")
GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
FIELD_RE = re.compile(r"^\*\*(.+?):\*\*[ \t]*(.*)$", re.MULTILINE)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class Report:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.ok: list[str] = []

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def passed(self, msg):
        self.ok.append(msg)


def strip_comments(text: str) -> str:
    return COMMENT_RE.sub("", text)


def read_text(rel: str, rep: Report) -> str | None:
    path = ROOT / rel
    if not path.is_file():
        rep.error(f"Нет файла `{rel}`.")
        return None
    return path.read_text(encoding="utf-8")


def surname_of(value: str) -> str | None:
    for name in PRACTITIONERS:
        if name.casefold() in value.casefold():
            return name
    return None


# ---------------------------------------------------------------- registration

def check_registration(rep: Report) -> None:
    raw = read_text("TEAM.md", rep)
    if raw is None:
        return
    text = strip_comments(raw)

    if PLACEHOLDER in text:
        rep.error(f"В `TEAM.md` осталось слово {PLACEHOLDER}: заполните все поля.")

    fields = {k.strip(): v.strip() for k, v in FIELD_RE.findall(text)}
    for name in TEAM_FIELDS:
        value = fields.get(name)
        if value is None:
            rep.error(f"В `TEAM.md` нет строки `**{name}:** …`. Не меняйте формат строк шаблона.")
        elif not value or value == PLACEHOLDER:
            rep.error(f"В `TEAM.md` не заполнено поле «{name}».")

    title = fields.get("Название", "")
    if title and title != PLACEHOLDER and len(title) > TITLE_MAX:
        rep.error(f"Название темы длиннее {TITLE_MAX} символов ({len(title)}).")

    raw_direction = fields.get("Направление", "")
    direction = raw_direction.translate(LOOKALIKES).strip()
    if raw_direction and raw_direction != PLACEHOLDER and not DIRECTION_RE.match(direction):
        rep.error(
            f"Направление «{fields['Направление']}» не распознано. "
            "Допустимо 2.1, от 2.2 A до 2.2 D или от 2.3 A до 2.3 E."
        )

    link = fields.get("Ссылка на данные", "")
    if link and link != PLACEHOLDER and not re.match(r"^https?://\S+$", link.strip("<>")):
        rep.error("Ссылка на данные должна начинаться с http:// или https:// и не содержать пробелов.")

    members = parse_members(text, rep)
    curator = fields.get("Куратор", "")
    if curator and curator != PLACEHOLDER:
        cur = surname_of(curator)
        if cur is None:
            rep.error(f"Куратор «{curator}» не найден среди преподавателей: {', '.join(PRACTITIONERS)}.")
        elif members and cur not in {m["practitioner"] for m in members}:
            rep.error(f"Куратор {cur} не является практиком ни одного участника команды.")

    if not rep.errors:
        rep.passed(f"`TEAM.md` заполнен: «{title}», направление {direction}, участников {len(members)}.")


def parse_members(text: str, rep: Report) -> list[dict]:
    lines = text.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip().startswith("|") and "ФИО" in l)
    except StopIteration:
        rep.error("В `TEAM.md` нет таблицы участников (строка заголовка с «ФИО»).")
        return []

    members = []
    for number, line in enumerate(lines[start + 2:], start=1):
        if not line.strip().startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 4:
            rep.error(f"В строке таблицы участников должно быть 4 столбца: `{line.strip()}`.")
            continue
        fio, group, login, practitioner = cells
        login = login.strip("`").lstrip("@")
        label = f"{number}" + (f" ({fio})" if fio and fio != PLACEHOLDER else "")
        if any(not c or c == PLACEHOLDER for c in (fio, group, login, practitioner)):
            rep.error(f"В таблице участников не заполнена строка {label}.")
            continue
        if not GITHUB_LOGIN_RE.match(login):
            rep.error(f"Строка {label}: «{login}» не похож на логин GitHub.")
        prac = surname_of(practitioner)
        if prac is None:
            rep.error(
                f"Строка {label}: практик «{practitioner}» не найден среди "
                f"{', '.join(PRACTITIONERS)}."
            )
        members.append({"fio": fio, "login": login.casefold(), "practitioner": prac})

    lo, hi = TEAM_SIZE
    if not lo <= len(members) <= hi:
        rep.error(f"В команде должно быть от {lo} до {hi} участников, в таблице {len(members)}.")
    logins = [m["login"] for m in members]
    if len(set(logins)) != len(logins):
        rep.error("В таблице участников повторяется логин GitHub.")
    return members


# ---------------------------------------------------------------- checkpoint 2

def notebook_has_outputs(path: Path) -> bool:
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    return any(
        cell.get("cell_type") == "code" and cell.get("outputs")
        for cell in nb.get("cells", [])
    )


def check_checkpoint2(rep: Report) -> None:
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if not notebooks:
        rep.error("В папке `notebooks/` нет ни одного ноутбука (.ipynb).")
    else:
        executed = [p.name for p in notebooks if notebook_has_outputs(p)]
        if executed:
            rep.passed(f"Выполненные ноутбуки: {', '.join(executed)}.")
        else:
            rep.error(
                "Ноутбуки в `notebooks/` не содержат результатов выполнения. "
                "Выполните ячейки и сохраните ноутбук вместе с выводом."
            )

    path = ROOT / "results" / "baseline.json"
    if not path.is_file():
        rep.error("Нет файла `results/baseline.json` с результатом baseline (формат — в HOWTO.md).")
    else:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            rep.error(f"`results/baseline.json` — некорректный JSON ({e}).")
            data = None
        if isinstance(data, dict):
            bad = False
            for key in ("model", "metric", "split"):
                if not isinstance(data.get(key), str) or not data[key].strip():
                    rep.error(f"В `results/baseline.json` поле `{key}` должно быть непустой строкой.")
                    bad = True
            if data.get("split") not in BASELINE_SPLITS and isinstance(data.get("split"), str):
                rep.error(f"В `results/baseline.json` поле `split` должно быть одним из: {', '.join(BASELINE_SPLITS)}.")
                bad = True
            value = data.get("value")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                rep.error("В `results/baseline.json` поле `value` должно быть числом.")
                bad = True
            if not bad:
                rep.passed(f"Baseline: {data['model']}, {data['metric']} = {value} ({data['split']}).")
        elif data is not None:
            rep.error("`results/baseline.json` должен содержать объект с полями model, metric, split, value.")

    req = ROOT / "requirements.txt"
    deps = []
    if req.is_file():
        deps = [l for l in req.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#")]
    if not deps:
        rep.error("`requirements.txt` пуст: укажите библиотеки проекта с версиями.")


# ---------------------------------------------------------------- final

def markdown_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = None
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def check_pdf(rel: str, rep: Report, must_contain: str | None = None) -> None:
    path = ROOT / rel
    if not path.is_file():
        rep.error(f"Нет файла `{rel}` в корне репозитория.")
        return
    with path.open("rb") as f:
        if f.read(5) != b"%PDF-":
            rep.error(f"`{rel}` не является PDF-файлом.")
            return
    try:
        from pypdf import PdfReader
    except ImportError:
        rep.warn(f"Библиотека pypdf недоступна, содержимое `{rel}` не проверено.")
        return
    try:
        reader = PdfReader(str(path))
        pages = len(reader.pages)
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as e:  # повреждённый или зашифрованный PDF
        rep.error(f"`{rel}` не открывается ({e}).")
        return
    rep.passed(f"`{rel}`: страниц {pages}.")
    if must_contain:
        normalized = re.sub(r"\s+", " ", text).casefold()
        if must_contain.casefold() not in normalized:
            if normalized.strip():
                rep.error(f"В `{rel}` не найден раздел «{must_contain}».")
            else:
                rep.warn(f"Из `{rel}` не удалось извлечь текст, наличие раздела «{must_contain}» не проверено.")


def check_final(rep: Report) -> None:
    readme = read_text("README.md", rep)
    if readme is not None:
        text = strip_comments(readme)
        if PLACEHOLDER in text:
            rep.error(f"В `README.md` осталось слово {PLACEHOLDER}.")
        sections = markdown_sections(text)
        for name in README_SECTIONS:
            if name not in sections:
                rep.error(f"В `README.md` нет раздела `## {name}`.")
            elif not sections[name]:
                rep.error(f"Раздел `## {name}` в `README.md` пуст.")

    data_readme = read_text("data/README.md", rep)
    if data_readme is not None and PLACEHOLDER in strip_comments(data_readme):
        rep.error(f"В `data/README.md` осталось слово {PLACEHOLDER}.")

    check_pdf("report.pdf", rep, must_contain="Ключевые решения")
    check_pdf("presentation.pdf", rep)


# ---------------------------------------------------------------- main

STAGES = {
    "registration": (("Регистрация", check_registration),),
    "checkpoint2": (("Регистрация", check_registration),
                    ("Контрольная точка 2", check_checkpoint2)),
    "final": (("Регистрация", check_registration),
              ("Контрольная точка 2", check_checkpoint2),
              ("Итоговая сдача", check_final)),
}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        print(f"Использование: {sys.argv[0]} {{{'|'.join(STAGES)}}}")
        return 2

    lines = []
    failed = False
    for title, check in STAGES[sys.argv[1]]:
        rep = Report()
        check(rep)
        mark = "❌" if rep.errors else "✅"
        lines.append(f"### {mark} {title}")
        lines += [f"- ✅ {m}" for m in rep.ok]
        lines += [f"- ⚠️ {m}" for m in rep.warnings]
        lines += [f"- ❌ {m}" for m in rep.errors]
        lines.append("")
        failed |= bool(rep.errors)

    lines.append("Этап не пройден: исправьте ошибки ❌ и сделайте push." if failed
                 else "Этап пройден.")
    report = "\n".join(lines)
    print(report)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
