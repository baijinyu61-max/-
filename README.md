# 智能移动机器人课程作业二

在课程的 50 柱场景中搜索无碰撞路径，再逐点构造五次 Bézier 轨迹。环境来自 [课程原仓库](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project)，检查的版本为 df1f00bc4cf181ea460a6118b5ce0a768843267c。

## 运行

需要 Python 3.10 或更新版本。在仓库根目录运行下面两条命令。

    python -m pip install -r requirements.txt
    python main.py

程序会显示两个窗口，分别为场景及三维路径，以及 x、y、z 随时间的曲线和原路径点。默认使用随机种子 42。无图形界面时可保存两张图及原始数值。

    python main.py --no-show --output results
    python benchmark.py --output results

## 文件与指标

- path_planner.py 搜索可见图最短路径，并实现用于对照的四、八邻域栅格 A*。
- trajectory_generator.py 构造逐点插值轨迹，用控制点细分检查连续曲线净空。
- flight_environment.py 保留课程场景生成、越界和碰撞接口，绘图可返回窗口对象。
- main.py 运行默认实例。输出中包括各节点时刻、位置、速度和加速度。
- benchmark.py 在相同种子上运行三种规划方法及轨迹对照。时间随机器负载变化。

标配路径净空阈值为 0.23 m，轨迹净空阈值为 0.20 m。场景中的固定柱体贯穿整个可飞高度。可见图的最短性相对于构造出的有限候选点成立。
