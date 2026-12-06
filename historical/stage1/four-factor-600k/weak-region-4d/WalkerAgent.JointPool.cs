using System;
using UnityEngine;

public partial class WalkerAgent
{
    [Serializable] class JointLevel { public int id; public float[] values; }
    [Serializable] class JointPool { public int version; public string[] fields; public JointLevel[] levels; }
    static JointPool jointPool;
    int jointSamplerMode;
    static int jointDraw;
    int jointDrawForEpisode;
    int jointLevelId = -1;
    int jointEpisode;
    float[] jointValues;
    static readonly string[] JointFields = { "slope_degrees", "ground_friction", "walker_damper_scale",
        "walker_left_arm_mass", "walker_right_arm_mass", "walker_left_leg_mass", "walker_right_leg_mass" };
    void BeginJointPool()
    {
        plrEpisodeLogged = false;
        plrEnabled = false;
        jointValues = null;
        jointLevelId = -1;
        jointEpisode++;
        float mode = m_ResetParams.GetWithDefault("joint_pool", 0f);
        if (mode == 0f) return;
        if (mode < 1f || mode > 7f || mode != Mathf.Floor(mode)) throw new InvalidOperationException("Unknown joint pool mode.");
        if (mode == 7f && m_ResetParams.GetWithDefault("terrain_pool_v1", 0f) != 4f)
            throw new InvalidOperationException("Four-factor regions require the bilateral pool.");
        if (m_ResetParams.GetWithDefault("residual_flat_probability", 0f) != 0f)
            throw new InvalidOperationException("Joint pool cannot be mixed with legacy flat sampling.");
        if (jointPool == null)
        {
            var terrainPool = m_ResetParams.GetWithDefault("terrain_pool_v1", 0f);
            var poolName = terrainPool == 2f ? "WalkerTerrainBandV1" : terrainPool == 1f ? "WalkerTerrainTrainV1" : "WalkerJointTrainV1";
            if (terrainPool == 3f) poolName = "WalkerLeftLegBandV1";
            if (terrainPool == 4f) poolName = "WalkerBilateralBandV2";
            var asset = Resources.Load<TextAsset>(poolName);
            if (asset == null) throw new InvalidOperationException("Joint training resource missing.");
            jointPool = JsonUtility.FromJson<JointPool>(asset.text);
            if (jointPool.version != 1 || jointPool.levels.Length != 64 || jointPool.fields.Length != 7)
                throw new InvalidOperationException("Invalid joint training pool.");
            for (int j = 0; j < 7; j++) if (jointPool.fields[j] != JointFields[j])
                throw new InvalidOperationException("Joint field ordering differs.");
            float[] lower = {-5f,.15f,1f,.75f,.75f,.75f,.75f};
            float[] upper = {5f,.6f,1.8f,1.25f,1.25f,1.25f,1.25f};
            if (terrainPool == 2f || terrainPool == 3f || terrainPool == 4f)
            {
                lower[0] = 5f;
                upper[0] = 7f;
                upper[1] = .45f;
            }
            for (int i = 0; i < 64; i++)
            {
                var level = jointPool.levels[i];
                if (level.id != i || level.values.Length != 7) throw new InvalidOperationException("Invalid joint level.");
                for (int j = 0; j < 7; j++) if (float.IsNaN(level.values[j]) ||
                    level.values[j] < lower[j] || level.values[j] > upper[j])
                    throw new InvalidOperationException("Joint parameter out of bounds.");
                if (mode == 7f) occupiedRegions[Region(i, true)] = true;
            }
            if (mode == 7f)
                Debug.Log("WeakRegion4D level map " + string.Join(",", Array.ConvertAll(jointPool.levels,
                    level => Region(level.id, true).ToString())));
        }
        EnsureDynamicsRandom();
        jointSamplerMode = (int)mode;
        plrEnabled = mode >= 2f && mode <= 4f;
        if (plrEnabled)
        {
            int session = (int)m_ResetParams.GetWithDefault("plr_session", 0f);
            if (session <= 0) throw new InvalidOperationException("Launch PLR using run.py.");
            plrDirectory = System.IO.Path.Combine(Application.persistentDataPath, "WalkerPLR", session.ToString());
            if (!System.IO.Directory.Exists(plrDirectory)) throw new InvalidOperationException("Missing PLR bridge directory.");
        }
        jointLevelId = jointSamplerMode >= 6 ? SelectWeakRegionLevel() :
            jointSamplerMode == 5 ? SelectFrontierLevel() : plrEnabled ? SelectPLRLevel() : dynamicsRandom.Next(64);
        if (plrEnabled) plrLastDraw[jointLevelId] = jointDraw;
        jointDrawForEpisode = ++jointDraw;
        jointValues = jointPool.levels[jointLevelId].values;
    }
    static readonly double[] frontierOffset = new double[64];
    static readonly bool[] occupiedRegions = new bool[16];
    static readonly int[,] regionHistory = new int[16,32];
    static readonly int[] regionCursor = new int[16], regionCount = new int[16], regionWins = new int[16];

    static int Region(int level, bool fourFactors)
    {
        var values = jointPool.levels[level].values;
        int terrain = (values[0] >= 6f ? 2 : 0) + (values[1] >= 0.30f ? 1 : 0);
        if (!fourFactors) return terrain;
        return 4 * terrain + (values[5] >= 1f ? 2 : 0) + (values[6] >= 1f ? 1 : 0);
    }

    void RecordRegion(bool success)
    {
        int region = Region(jointLevelId, jointSamplerMode == 7), cursor = regionCursor[region];
        regionWins[region] -= regionHistory[region,cursor];
        regionHistory[region,cursor] = success ? 1 : 0;
        regionWins[region] += regionHistory[region,cursor];
        regionCursor[region] = (cursor + 1) % 32;
        regionCount[region] = Math.Min(32, regionCount[region] + 1);
    }

    int SelectWeakRegionLevel()
    {
        if (jointDraw < 64) return jointDraw;
        if (dynamicsRandom.NextDouble() < 0.5) return dynamicsRandom.Next(64);
        double lowest = double.PositiveInfinity;
        int chosen = -1, ties = 0;
        bool fourFactors = jointSamplerMode == 7;
        for (int region = 0; region < (fourFactors ? 16 : 4); region++)
        {
            if (fourFactors && !occupiedRegions[region]) continue;
            double rate = (1.0 + regionWins[region]) / (2 + regionCount[region]);
            if (rate < lowest) { lowest = rate; chosen = region; ties = 1; }
            else if (rate == lowest && dynamicsRandom.Next(++ties) == 0) chosen = region;
        }
        int selected = -1, eligible = 0;
        for (int level = 0; level < 64; level++)
            if (Region(level, fourFactors) == chosen && dynamicsRandom.Next(++eligible) == 0) selected = level;
        if (selected < 0) throw new InvalidOperationException("Empty weak-region training quadrant");
        return selected;
    }
    int SelectFrontierLevel()
    {
        if (jointDraw < 64) return jointDraw;
        if (dynamicsRandom.NextDouble() < 0.25) return dynamicsRandom.Next(64);
        double total = 0;
        foreach (double offset in frontierOffset) total += 0.25 - offset * offset;
        if (total <= 0) return dynamicsRandom.Next(64);
        double threshold = dynamicsRandom.NextDouble() * total;
        for (int level = 0; level < 64; level++)
        {
            threshold -= 0.25 - frontierOffset[level] * frontierOffset[level];
            if (threshold < 0) return level;
        }
        return 63;
    }

    [Serializable] class PLRScores { public int updates; public float[] scores; }
    static int[] plrLastDraw = new int[64];
    static int plrLastUpdate;
    bool plrEpisodeLogged;
    bool plrEnabled;
    string plrDirectory;

    int SelectPLRLevel()
    {
        // First cover every terrain once, then rank replay with staleness.
        if (jointDraw < 64) return jointDraw;
        string path = System.IO.Path.Combine(plrDirectory, "scores.json");
        if (!System.IO.File.Exists(path))
        {
            if (jointDraw > 640) throw new InvalidOperationException("PLR received no PPO scores after 640 draws.");
            return dynamicsRandom.Next(64);
        }
        string json;
        using (var stream = new System.IO.FileStream(path, System.IO.FileMode.Open,
            System.IO.FileAccess.Read, System.IO.FileShare.ReadWrite | System.IO.FileShare.Delete))
        using (var reader = new System.IO.StreamReader(stream)) json = reader.ReadToEnd();
        var state = JsonUtility.FromJson<PLRScores>(json);
        if (state.scores == null || state.scores.Length != 64) throw new InvalidOperationException("Invalid PLR score snapshot.");
        plrLastUpdate = state.updates;
        double[] weights = new double[64];
        double rankSum = 0, ageSum = 0;
        float inverseTemperature = m_ResetParams.GetWithDefault("plr_inverse_temperature", 1f);
        for (int i = 0; i < 64; i++)
        {
            if (float.IsNaN(state.scores[i]) || float.IsInfinity(state.scores[i]) || state.scores[i] < 0)
                throw new InvalidOperationException("Invalid PLR score.");
            int rank = 1;
            for (int j = 0; j < 64; j++) if (state.scores[j] > state.scores[i]) rank++;
            weights[i] = inverseTemperature == 1f ? 1.0 / rank : Math.Pow(rank, -inverseTemperature);
            rankSum += weights[i];
            ageSum += Math.Max(1, jointDraw - plrLastDraw[i]);
        }
        if (jointSamplerMode >= 3) return SelectGroupReplay(state);
        double u = dynamicsRandom.NextDouble();
        for (int i = 0; i < 64; i++)
        {
            u -= 0.9 * weights[i] / rankSum + 0.1 * Math.Max(1, jointDraw - plrLastDraw[i]) / ageSum;
            if (u <= 0) return i;
        }
        return 63;
    }

    void LogPLRFirstAction()
    {
        if (!plrEnabled || !routeActive || plrEpisodeLogged) return;
        // ML-Agents' wire ID is m_EpisodeId, NOT Unity GetInstanceID().
        var field = typeof(Unity.MLAgents.Agent).GetField("m_EpisodeId",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        if (field == null) throw new InvalidOperationException("ML-Agents protocol ID field changed.");
        int protocolId = (int)field.GetValue(this);
        System.IO.File.AppendAllText(System.IO.Path.Combine(plrDirectory, "agent-" + protocolId + ".csv"),
            jointDrawForEpisode + "," + jointLevelId + "\n");
        plrEpisodeLogged = true;
    }



    [Serializable] class JointGroups { public int version; public int[] groups; }
    static JointGroups jointGroups;
    int SelectGroupReplay(PLRScores state)
    {
        if (jointGroups == null)
        {
            var asset = Resources.Load<TextAsset>("WalkerJointGroupsV1");
            if (asset == null) throw new InvalidOperationException("Missing joint group definitions.");
            jointGroups = JsonUtility.FromJson<JointGroups>(asset.text);
            if (jointGroups.version != 1 || jointGroups.groups.Length != 64)
                throw new InvalidOperationException("Invalid joint groups.");
        }
        int groupCount = jointSamplerMode == 3 ? 4 : 1;
        int[] sizes = new int[groupCount];
        double[] rankWeights = new double[64], rankSums = new double[groupCount], ageSums = new double[groupCount];
        for (int i = 0; i < 64; i++)
        {
            int group = jointSamplerMode == 3 ? jointGroups.groups[i] : 0;
            if (group < 0 || group >= groupCount) throw new InvalidOperationException("Invalid joint group index.");
            int rank = 1;
            for (int j = 0; j < 64; j++)
                if ((jointSamplerMode == 4 || jointGroups.groups[j] == group) && state.scores[j] > state.scores[i]) rank++;
            rankWeights[i] = 1.0 / rank;
            rankSums[group] += rankWeights[i];
            ageSums[group] += Math.Max(1, jointDraw - plrLastDraw[i]);
            sizes[group]++;
        }
        foreach (int size in sizes) if (size == 0) throw new InvalidOperationException("Empty joint group.");
        double[] probabilities = new double[64];
        double sum = 0;
        for (int i = 0; i < 64; i++)
        {
            int group = jointSamplerMode == 3 ? jointGroups.groups[i] : 0;
            probabilities[i] = 0.2 / 64 + 0.8 / groupCount *
                (0.9 * rankWeights[i] / rankSums[group] + 0.1 * Math.Max(1, jointDraw - plrLastDraw[i]) / ageSums[group]);
            sum += probabilities[i];
        }
        if (Math.Abs(sum - 1) > 1e-9) throw new InvalidOperationException("Joint probabilities do not sum to one.");
        double u = dynamicsRandom.NextDouble();
        int selected = 63;
        for (int i = 0; i < 64; i++) { u -= probabilities[i]; if (u <= 0) { selected = i; break; } }
        var fields = new System.Collections.Generic.List<string>();
        fields.Add((jointDraw+1).ToString()); fields.Add(state.updates.ToString()); fields.Add(selected.ToString());
        foreach (double probability in probabilities) fields.Add(probability.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        System.IO.File.AppendAllText(System.IO.Path.Combine(plrDirectory, "sampling-audit.csv"), string.Join(",", fields) + "\n");
        return selected;
    }

}
