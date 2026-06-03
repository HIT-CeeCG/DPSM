1. SM活动性指标
指标名称	含义
smsp__warps_active.sum.peak_sustained	所有SM中活跃的warp总数（峰值持续）
smsp__warps_active.min.peak_sustained	单个SM中活跃的warp数最小值（峰值持续）
smsp__warps_active.max.peak_sustained	单个SM中活跃的warp数最大值（峰值持续）
smsp__warps_active.avg.peak_sustained	单个SM中活跃的warp数平均值（峰值持续）
sm__warps_active.sum.per_cycle_active	每个活跃周期中所有SM的活跃warp总数
sm__warps_active.sum.pct_of_peak_sustained_active	活跃warp数占峰值持续活跃warp数的百分比（总和）
sm__warps_active.min.pct_of_peak_sustained_active	活跃warp数占峰值持续活跃warp数的百分比（最小值）
sm__warps_active.max.pct_of_peak_sustained_active	活跃warp数占峰值持续活跃warp数的百分比（最大值）
sm__warps_active.avg.pct_of_peak_sustained_active	活跃warp数占峰值持续活跃warp数的百分比（平均值）
2. SM周期指标
指标名称	含义
smsp__cycles_elapsed.sum	所有SM的总运行周期数
smsp__cycles_elapsed.min	单个SM的最小运行周期数
smsp__cycles_elapsed.max	单个SM的最大运行周期数
smsp__cycles_elapsed.avg	单个SM的平均运行周期数
smsp__cycles_active.sum	所有SM的总活跃周期数
smsp__cycles_active.min	单个SM的最小活跃周期数
smsp__cycles_active.max	单个SM的最大活跃周期数
smsp__cycles_active.avg	单个SM的平均活跃周期数
3. SM吞吐量指标
指标名称	含义
sm__throughput.sum.pct_of_peak_sustained_elapsed	所有SM的总吞吐量占峰值持续吞吐量的百分比
sm__throughput.min.pct_of_peak_sustained_elapsed	单个SM的最小吞吐量占峰值持续吞吐量的百分比
sm__throughput.max.pct_of_peak_sustained_elapsed	单个SM的最大吞吐量占峰值持续吞吐量的百分比
sm__throughput.avg.pct_of_peak_sustained_elapsed	单个SM的平均吞吐量占峰值持续吞吐量的百分比
4. 其他指标
指标名称	含义
smsp__maximum_warps_avg_per_active_cycle	每个活跃周期中平均最大warp数
sm__maximum_warps_per_active_cycle_pct	每个活跃周期中最大warp数占峰值的百分比
launch__sm_count	启动的SM总数

1. 活跃warp数（sm__warps_active）
意义：衡量SM的计算资源利用率

优化目标：

高 sum.pct_of_peak_sustained_active（接近100%）

低 min 和 max 差异（负载均衡）

2. 吞吐量（sm__throughput）
意义：衡量SM的计算和内存访问效率

优化目标：

高 avg.pct_of_peak_sustained_elapsed（接近100%）

低 min 和 max 差异（避免瓶颈）

3. 周期数（smsp__cycles_elapsed）
意义：衡量SM的运行时间

优化目标：

低 sum（减少总运行时间）

高 active 占比（减少空闲周期）

4190065531
4260392538