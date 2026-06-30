"""
database.py — 数据库操作工具模块
==============================
封装 MySQL 数据库的连接管理和 CRUD（增删改查）操作。
使用 PyMySQL 库，所有查询以字典（DictCursor）形式返回结果。

主要功能：
  - 获取数据库连接（支持指定库名）
  - 执行单条/多条 SQL 语句
  - 查询单条/多条记录
  - 执行 .sql 脚本文件建表
"""

import pymysql
from pymysql.cursors import DictCursor

import health_agent.config as config


def get_server_connection():
    """获取 MySQL 服务器级连接（不指定数据库）。
    
    用于建库、删除库等不依赖特定库的操作。
    返回一个自动提交、游标返回字典的 PyMySQL 连接对象。
    
    Returns:
        pymysql.connections.Connection: 数据库连接对象
    """
    return pymysql.connect(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        charset="utf8mb4",
        cursorclass=DictCursor,  # 查询结果以字典列表形式返回
        autocommit=True,          # 每条 SQL 自动提交
    )


def get_connection(database: str | None = None):
    """获取指定数据库的连接。
    
    Args:
        database: 数据库名。若为 None，则使用配置文件中的默认库名。
    
    Returns:
        pymysql.connections.Connection: 数据库连接对象
    """
    return pymysql.connect(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        database=database or config.MYSQL_DATABASE,
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=True,
    )


def execute(sql: str, params=None, database: str | None = None):
    """执行单条增删改 SQL 语句（INSERT/UPDATE/DELETE）。
    
    使用 with 语句自动管理连接和游标生命周期。
    
    Args:
        sql: 要执行的 SQL 语句，可使用 %s 作为参数占位符
        params: 参数元组或字典，用于安全地填充 SQL 中的占位符
        database: 目标数据库名，默认使用配置中的库
    
    Returns:
        int: INSERT 操作返回的自增主键 ID（lastrowid）
    """
    with get_connection(database) as conn:
        with conn.cursor() as cursor:
            cursor.execute(sql, params or ())
            return cursor.lastrowid


def executemany(sql: str, rows, database: str | None = None):
    """批量执行同一条 SQL 语句，每条使用不同参数。
    
    适用于批量 INSERT 场景，比循环调用 execute 效率更高。
    
    Args:
        sql: 要批量执行的 SQL 语句
        rows: 参数列表，每个元素是一个参数元组
        database: 目标数据库名
    
    Returns:
        int: 受影响的总行数（rowcount）
    """
    with get_connection(database) as conn:
        with conn.cursor() as cursor:
            cursor.executemany(sql, rows)
            return cursor.rowcount


def query(sql: str, params=None, database: str | None = None):
    """执行 SELECT 查询并返回所有结果行。
    
    Args:
        sql: SELECT 查询语句
        params: 查询参数
        database: 目标数据库名
    
    Returns:
        list[dict]: 结果行列表，每行是一个字典（字段名 → 值）
    """
    with get_connection(database) as conn:
        with conn.cursor() as cursor:
            cursor.execute(sql, params or ())
            return cursor.fetchall()


def query_one(sql: str, params=None, database: str | None = None):
    """执行 SELECT 查询，只返回第一行结果。
    
    常用于按主键查询、获取最新记录等场景。
    
    Args:
        sql: SELECT 查询语句
        params: 查询参数
        database: 目标数据库名
    
    Returns:
        dict | None: 查询到的第一行字典，无结果时返回 None
    """
    rows = query(sql, params, database)
    return rows[0] if rows else None


def run_sql_script(path: str):
    """读取并执行一个 .sql 脚本文件（如 schema.sql）。
    
    按分号 ; 分割每条语句并逐一执行。
    使用服务器级连接，因为脚本中通常包含 CREATE DATABASE 等语句。
    
    Args:
        path: .sql 文件的路径
    """
    with open(path, "r", encoding="utf-8") as f:
        script = f.read()
    # 按分号分割，过滤空语句
    statements = [s.strip() for s in script.split(";") if s.strip()]
    with get_server_connection() as conn:
        with conn.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)
