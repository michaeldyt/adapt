using System;
using System.Globalization;
using System.IO;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgentsExamples;

// Opt-in via environment_parameters.fixed_route. No new observations or actions.
public partial class WalkerAgent
{
    WalkerFrictionControl routeFriction;
    System.Random routeTerrainRandom;
    bool routeEnabled, routeActive, targetSettingsSaved;
    int originalMaxStep, routeEpisode;
    float routeElapsed, routeDistance, routeRadius, routeTimeout, originalSpeed;
    Vector3 routeStart, routeForward, routeGoal;
    TargetController routeTargetController;
    bool originalRespawn, originalFallRespawn;
    Rigidbody routeTargetBody;
    bool originalKinematic;
    Collider[] routeTargetColliders;
    bool[] originalColliderEnabled;
    static readonly string RouteSession = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss") + "-" + Guid.NewGuid().ToString("N").Substring(0, 8);
    static string routeCsv;

    string firstFallContact;
    int terminalContactCount;
    float contactElapsed;

    void QueueRouteFall(GroundContact contact)
    {
        if (!routeActive) return;
        if (terminalContactCount++ == 0)
        {
            firstFallContact = contact.gameObject.name.Replace(',', '_');
            contactElapsed = routeElapsed;
        }
    }

    bool BeginFixedRoute()
    {
        BeginJointPool();
        // Opt-in joint terrain sampling. Fixed ranges consume no RNG, preserving
        // the original recipe's damping/mass sampling sequence when unused.
        float episodeSlope = SampleDynamics("slope_degrees", 0f, -20f, 20f);
        float episodeFriction = SampleDynamics("ground_friction", 0.6f, 0f, 1f);
        ApplyRouteDynamics();
        bool requested = m_ResetParams.GetWithDefault("fixed_route", 0f) > 0.5f;
        float flatProbability = m_ResetParams.GetWithDefault("residual_flat_probability", 0f);
        bool sampleFlat = false;
        if (requested && flatProbability > 0f)
        {
            if (routeTerrainRandom == null)
            {
                int seed = (int)m_ResetParams.GetWithDefault("residual_terrain_seed", 456f);
                // Use stable hierarchy indices so each arena has its own reproducible sequence.
                for (Transform node = transform; node != null; node = node.parent)
                    seed = unchecked(seed * 31 + node.GetSiblingIndex());
                routeTerrainRandom = new System.Random(seed);
            }
            sampleFlat = routeTerrainRandom.NextDouble() < flatProbability;
        }
        if (routeFriction == null) routeFriction = gameObject.AddComponent<WalkerFrictionControl>();
        routeFriction.Apply(requested && m_ResetParams.GetWithDefault("friction_control", 0f) > 0.5f,
            sampleFlat ? 0.6f : episodeFriction,
            m_ResetParams.GetWithDefault("friction_use_minimum", 0f) > 0.5f);
        foreach (var part in m_JdController.bodyPartsList)
        {
            if (part.groundContact == null) continue;
            if (requested) part.groundContact.deferEpisodeEnd = QueueRouteFall;
            else part.groundContact.deferEpisodeEnd = null;
        }
        terminalContactCount = 0;
        firstFallContact = "";
        contactElapsed = -1f;
        if (!requested)
        {
            if (routeEnabled)
            {
                MaxStep = originalMaxStep;
                MTargetWalkingSpeed = originalSpeed;
                RestoreRouteTarget();
            }
            ApplyRouteSlope(false, Vector3.forward);
            routeEnabled = false;
            return false;
        }
        if (!routeEnabled)
        {
            originalMaxStep = MaxStep;
            originalSpeed = MTargetWalkingSpeed;
        }
        routeEnabled = true;
        MaxStep = 0; // Explicit simulation-time timeout below.
        routeDistance = Mathf.Max(1f, m_ResetParams.GetWithDefault("route_distance", 6f));
        routeRadius = Mathf.Clamp(m_ResetParams.GetWithDefault("route_radius", 0.75f), 0.1f, routeDistance * 0.25f);
        routeTimeout = Mathf.Max(1f, m_ResetParams.GetWithDefault("route_timeout", 10f));
        MTargetWalkingSpeed = m_ResetParams.GetWithDefault("route_speed", 2f);
        // BodyPart.Reset restored the entire original pose; don't rotate only hips.
        routeForward = Vector3.ProjectOnPlane(hips.forward, Vector3.up).normalized;
        if (routeForward.sqrMagnitude < 0.5f) routeForward = Vector3.forward;
        ApplyRouteSlope(m_ResetParams.GetWithDefault("slope_control", 0f) > 0.5f, routeForward,
            sampleFlat ? 0f : episodeSlope);
        routeForward = Vector3.ProjectOnPlane(routeForward, routeNormal).normalized;
        routeStart = hips.position;
        routeGoal = routeStart + routeForward * routeDistance;
        ValidateSlopeGoal();
        ConfigureRouteTarget();
        routeElapsed = 0f;
        routeActive = true;
        return true;
    }

    void ConfigureRouteTarget()
    {
        if (!targetSettingsSaved)
        {
            routeTargetController = target.GetComponent<TargetController>();
            if (routeTargetController != null)
            {
                originalRespawn = routeTargetController.respawnIfTouched;
                originalFallRespawn = routeTargetController.respawnIfFallsOffPlatform;
            }
            routeTargetBody = target.GetComponent<Rigidbody>();
            if (routeTargetBody != null) originalKinematic = routeTargetBody.isKinematic;
            routeTargetColliders = target.GetComponentsInChildren<Collider>();
            originalColliderEnabled = new bool[routeTargetColliders.Length];
            for (int i = 0; i < routeTargetColliders.Length; i++)
                originalColliderEnabled[i] = routeTargetColliders[i].enabled;
            targetSettingsSaved = true;
        }
        if (routeTargetController != null)
        {
            routeTargetController.respawnIfTouched = false;
            routeTargetController.respawnIfFallsOffPlatform = false;
        }
        if (routeTargetBody != null) routeTargetBody.isKinematic = true;
        // Target is a visual marker, not an obstacle. Success uses hips distance.
        foreach (var collider in routeTargetColliders) collider.enabled = false;
        target.position = routeGoal;
    }

    void RestoreRouteTarget()
    {
        if (!targetSettingsSaved) return;
        if (routeTargetController != null)
        {
            routeTargetController.respawnIfTouched = originalRespawn;
            routeTargetController.respawnIfFallsOffPlatform = originalFallRespawn;
        }
        if (routeTargetBody != null) routeTargetBody.isKinematic = originalKinematic;
        for (int i = 0; i < routeTargetColliders.Length; i++)
            routeTargetColliders[i].enabled = originalColliderEnabled[i];
    }

    bool TickFixedRoute()
    {
        if (!routeEnabled || !routeActive) return false;
        // All callbacks from the preceding simulation step have now been delivered.
        // Report before reset. Preserve a real first-step fall, including a zero timer.
        if (terminalContactCount > 0)
        {
            ReportRoute("fall");
            EndEpisode();
            return true;
        }
        routeElapsed += Time.fixedDeltaTime;
        string outcome = null;
        if (Vector3.Dot(hips.position - routeStart, routeNormal) < -2f) outcome = "fall";
        else if (Vector3.ProjectOnPlane(hips.position - routeGoal, routeNormal).magnitude <= routeRadius)
            outcome = "success";
        else if (routeElapsed >= routeTimeout) outcome = "timeout";
        if (outcome == null) return false;
        ReportRoute(outcome);
        EndEpisode();
        return true;
    }

    void FinishUnreportedRoute()
    {
        if (!routeActive) return;
        // Called before resetting bodies. GroundContact already set touchingGround.
        bool fell = terminalContactCount > 0;
        foreach (var bp in m_JdController.bodyPartsList)
            if (bp.groundContact != null && bp.groundContact.agentDoneOnGroundContact && bp.groundContact.touchingGround)
                fell = true;
        ReportRoute(fell ? "fall" : "interrupted");
    }

    void ReportRoute(string outcome)
    {
        if (!routeActive) return;
        routeActive = false;
        float progress = Vector3.Dot(hips.position - routeStart, routeForward);
        if ((jointSamplerMode == 6 || jointSamplerMode == 7) && jointLevelId >= 0 && outcome != "interrupted")
            RecordRegion(outcome == "success");
        if (jointSamplerMode == 5 && jointLevelId >= 0 && outcome != "interrupted")
        {
            double target = outcome == "success" ? 0.5 : -0.5;
            frontierOffset[jointLevelId] += 0.1 * (target - frontierOffset[jointLevelId]);
        }
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Route/Success", outcome == "success" ? 1f : 0f);
        stats.Add("Route/Fall", outcome == "fall" ? 1f : 0f);
        stats.Add("Route/Timeout", outcome == "timeout" ? 1f : 0f);
        stats.Add("Route/Interrupted", outcome == "interrupted" ? 1f : 0f);
        stats.Add("Route/DurationSeconds", routeElapsed);
        stats.Add("Route/ForwardDistance", progress);
        if (routeCsv == null)
        {
            var directory = Path.Combine(Application.persistentDataPath, "WalkerRouteLogs");
            Directory.CreateDirectory(directory);
            routeCsv = Path.Combine(directory, "route-" + RouteSession + ".csv");
            File.WriteAllText(routeCsv, "agent,episode,outcome,seconds,forward_distance,target_distance,target_speed,friction_control,ground_static_friction,ground_dynamic_friction,body_friction,friction_combine,slope_control,slope_degrees,ground_normal_x,ground_normal_y,ground_normal_z,terminal_contacts,first_fall_part,first_contact_seconds,end_forward_speed,force_scale,damper_scale,max_joint_force_limit,joint_drive_damper,joint_spring,left_arm_mass_scale,right_arm_mass_scale,left_leg_mass_scale,right_leg_mass_scale,left_arm_mass_kg,right_arm_mass_kg,left_leg_mass_kg,right_leg_mass_kg,total_mass_kg,joint_level_id,joint_episode\n");
            Debug.Log("Walker fixed-route CSV: " + routeCsv);
        }
        File.AppendAllText(routeCsv, string.Format(CultureInfo.InvariantCulture,
            "{0},{1},{2},{3:F4},{4:F4},{5:F4},{6:F4},{7},{8},{9},{10},{11:F4},{12:F4},{13}\n", GetInstanceID(), ++routeEpisode,
            outcome, routeElapsed, progress, routeDistance, MTargetWalkingSpeed, routeFriction.CsvValues, SlopeCsvValues,
            terminalContactCount, firstFallContact, contactElapsed, Vector3.Dot(GetAvgVelocity(), routeForward), DynamicsCsvValues + "," + jointLevelId + "," + jointEpisode));
    }
}
