using System;
using System.Globalization;
using UnityEngine;
using Unity.MLAgents.Sensors;

public partial class WalkerAgent
{
    bool dynamicsCaptured;
    float originalForceLimit, originalDriveDamper, originalDriveSpring;
    float forceScale = 1f, damperScale = 1f;

    static readonly string[] MassParameters =
    {
        "walker_left_arm_mass", "walker_right_arm_mass", "walker_left_leg_mass", "walker_right_leg_mass"
    };

    Rigidbody[][] limbGroups;
    float[][] originalMasses;
    Vector3[][] originalInertias;
    bool[][] originalAutomaticInertia;
    readonly float[] massScales = { 1f, 1f, 1f, 1f };
    float torsoMass;
    System.Random dynamicsRandom;

    void CaptureLimbMasses()
    {
        Transform[][] groups =
        {
            new[] { armL, forearmL, handL }, new[] { armR, forearmR, handR },
            new[] { thighL, shinL, footL }, new[] { thighR, shinR, footR }
        };
        limbGroups = new Rigidbody[groups.Length][];
        originalMasses = new float[groups.Length][];
        originalInertias = new Vector3[groups.Length][];
        originalAutomaticInertia = new bool[groups.Length][];
        for (int group = 0; group < groups.Length; group++)
        {
            int count = groups[group].Length;
            limbGroups[group] = new Rigidbody[count];
            originalMasses[group] = new float[count];
            originalInertias[group] = new Vector3[count];
            originalAutomaticInertia[group] = new bool[count];
            for (int i = 0; i < count; i++)
            {
                var body = m_JdController.bodyPartsDict[groups[group][i]].rb;
                limbGroups[group][i] = body;
                originalMasses[group][i] = body.mass;
                originalInertias[group][i] = body.inertiaTensor;
                originalAutomaticInertia[group][i] = body.automaticInertiaTensor;
            }
        }
        foreach (Transform part in new[] { hips, chest, spine, head })
            torsoMass += m_JdController.bodyPartsDict[part].rb.mass;
    }

    float SampleDynamics(string parameter, float fallback, float lower, float upper)
    {
        if (jointValues != null)
            for (int i = 0; i < JointFields.Length; i++)
                if (JointFields[i] == parameter) return jointValues[i];
        float fixedValue = m_ResetParams.GetWithDefault(parameter, fallback);
        float min = m_ResetParams.GetWithDefault(parameter + "_min", fixedValue);
        float max = m_ResetParams.GetWithDefault(parameter + "_max", fixedValue);
        if (!(lower <= min && min <= max && max <= upper))
            throw new ArgumentOutOfRangeException(parameter, "Invalid Walker dynamics range.");
        if (min == max) return min;

        EnsureDynamicsRandom();
        return Mathf.Lerp(min, max, (float)dynamicsRandom.NextDouble());
    }

    void EnsureDynamicsRandom()
    {
        if (dynamicsRandom == null)
        {
            int seed = (int)m_ResetParams.GetWithDefault("walker_dynamics_seed", 456f);
            for (Transform node = transform; node != null; node = node.parent)
                seed = unchecked(seed * 31 + node.GetSiblingIndex());
            dynamicsRandom = new System.Random(seed);
        }
    }

    void ApplyLimbMasses()
    {
        for (int group = 0; group < limbGroups.Length; group++)
        {
            float scale = SampleDynamics(MassParameters[group], 1f, 0.25f, 4f);
            if (scale == massScales[group]) continue;
            for (int i = 0; i < limbGroups[group].Length; i++)
            {
                var body = limbGroups[group][i];
                body.mass = originalMasses[group][i] * scale;
                // Uniform density change at fixed geometry scales mass and principal moments together.
                body.automaticInertiaTensor = scale == 1f && originalAutomaticInertia[group][i];
                if (!body.automaticInertiaTensor)
                    body.inertiaTensor = originalInertias[group][i] * scale;
            }
            massScales[group] = limbGroups[group][0].mass / originalMasses[group][0];
        }
    }

    void AddDynamicsObservations(VectorSensor sensor, bool hidden)
    {
        sensor.AddObservation(hidden ? 0f : (m_JdController.jointDampen / originalDriveDamper - 1f));
        foreach (float scale in massScales)
            sensor.AddObservation(hidden ? 0f : (scale - 1f) / 0.25f);
    }

    void ApplyRouteDynamics()
    {
        if (!dynamicsCaptured)
        {
            originalForceLimit = m_JdController.maxJointForceLimit;
            originalDriveDamper = m_JdController.jointDampen;
            originalDriveSpring = m_JdController.maxJointSpring;
            CaptureLimbMasses();
            dynamicsCaptured = true;
        }
        float nextForce = m_ResetParams.GetWithDefault("walker_force_scale", 1f);
        float nextDamper = SampleDynamics("walker_damper_scale", 1f, 0f, 16f);
        ApplyLimbMasses();
        if (float.IsNaN(nextForce) || float.IsInfinity(nextForce) || nextForce <= 0f || nextForce > 1f ||
            float.IsNaN(nextDamper) || float.IsInfinity(nextDamper) || nextDamper < 0f || nextDamper > 16f)
            throw new ArgumentOutOfRangeException("Walker dynamics: force in (0,1], drive damper in [0,16].");
        if (nextForce == forceScale && nextDamper == damperScale) return;
        float ratio = nextForce / forceScale;
        m_JdController.maxJointForceLimit = originalForceLimit * nextForce;
        m_JdController.jointDampen = originalDriveDamper * nextDamper;
        foreach (var part in m_JdController.bodyPartsList)
        {
            if (part.joint == null) continue;
            var drive = part.joint.slerpDrive;
            drive.maximumForce *= ratio;
            drive.positionDamper = m_JdController.jointDampen;
            part.joint.slerpDrive = drive;
            // Preserve the existing normalized strength observation, not an extra dynamics cue.
            part.currentStrength *= ratio;
        }
        forceScale = nextForce;
        damperScale = nextDamper;
    }

    string DynamicsCsvValues
    {
        get
        {
            if (!Mathf.Approximately(m_JdController.maxJointForceLimit, originalForceLimit * forceScale) ||
                !Mathf.Approximately(m_JdController.jointDampen, originalDriveDamper * damperScale) ||
                !Mathf.Approximately(m_JdController.maxJointSpring, originalDriveSpring))
                throw new InvalidOperationException("Walker dynamics controller was overwritten.");
            foreach (var part in m_JdController.bodyPartsList)
            {
                if (part.joint == null) continue;
                var drive = part.joint.slerpDrive;
                if (!Mathf.Approximately(drive.positionDamper, m_JdController.jointDampen) ||
                    !Mathf.Approximately(drive.positionSpring, originalDriveSpring) ||
                    drive.maximumForce < 0f || drive.maximumForce > m_JdController.maxJointForceLimit + 0.01f)
                    throw new InvalidOperationException("Walker joint dynamics do not match requested condition.");
            }
            var fields = new System.Collections.Generic.List<float>
            {
                forceScale, m_JdController.jointDampen / originalDriveDamper,
                m_JdController.maxJointForceLimit, m_JdController.jointDampen,
                m_JdController.maxJointSpring
            };
            fields.AddRange(massScales);
            float totalMass = torsoMass;
            for (int group = 0; group < limbGroups.Length; group++)
            {
                float groupMass = 0f;
                for (int i = 0; i < limbGroups[group].Length; i++)
                {
                    var body = limbGroups[group][i];
                    float scale = massScales[group];
                    if (!Mathf.Approximately(body.mass, originalMasses[group][i] * scale) ||
                        (scale != 1f && (body.inertiaTensor - originalInertias[group][i] * scale).sqrMagnitude > 0.000001f))
                        throw new InvalidOperationException("Walker limb mass or inertia does not match its observation.");
                    groupMass += body.mass;
                }
                fields.Add(groupMass);
                totalMass += groupMass;
            }
            fields.Add(totalMass);
            return string.Join(",", fields.ConvertAll(value => value.ToString("G9", CultureInfo.InvariantCulture)));
        }
    }
}
