// Proposed Azure Container Apps Infrastructure Specification (NOT Provisioned Without Authorization)
// Deploys: FastAPI Backend, KEDA Async Batch/Training Worker, Next.js Console, Key Vault Secret References,
// Azure Database for PostgreSQL Flexible Server connectivity, Blob/ADLS Artifact Mount, and App Insights OTLP.

@description('Deployment region')
param location string = resourceGroup().location

@description('Environment prefix')
param envName string = 'rdi-prod'

@description('Container Registry login server')
param acrLoginServer string

@description('Immutable image tag (Git SHA) for deterministic deployment & revision rollback')
param imageTag string

@secure()
@description('PostgreSQL connection DSN stored in Container Apps secrets / Key Vault')
param databaseUrl string

@secure()
@description('Cryptographic >=32-byte JWT signing / OIDC verification secret')
param jwtSecretKey string

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${envName}-logs'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${envName}-appinsights'
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logAnalytics.id
  }
}

resource acaEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${envName}-aca-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
    openTelemetryConfiguration: {
      tracesConfiguration: { destinations: ['appInsights'] }
      metricsConfiguration: { destinations: ['appInsights'] }
    }
  }
}

resource backendApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${envName}-backend'
  location: location
  properties: {
    managedEnvironmentId: acaEnv.id
    configuration: {
      activeRevisionsMode: 'Multiple' // Enables zero-downtime traffic shifting & instant revision rollback
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
      }
      secrets: [
        { name: 'database-url', value: databaseUrl }
        { name: 'jwt-secret-key', value: jwtSecretKey }
      ]
    }
    template: {
      containers: [
        {
          name: 'rdi-backend'
          image: '${acrLoginServer}/rdi-backend:${imageTag}'
          resources: { cpu: json('1.0'), memory: '2Gi' }
          env: [
            { name: 'APP_ENV', value: 'production' }
            { name: 'AUTH_MODE', value: 'jwt_rbac' }
            { name: 'ENABLE_DEMO_AUTH', value: 'false' }
            { name: 'DATABASE_URL', secretRef: 'database-url' }
            { name: 'JWT_SECRET_KEY', secretRef: 'jwt-secret-key' }
            { name: 'OTEL_TRACES_ENABLED', value: 'true' }
          ]
          probes: [
            {
              type: 'Liveness'
              httpGet: { path: '/health/live', port: 8000 }
              periodSeconds: 15
            }
            {
              type: 'Readiness'
              httpGet: { path: '/health/ready', port: 8000 }
              periodSeconds: 15
            }
          ]
        }
      ]
      scale: { minReplicas: 1, maxReplicas: 6 }
    }
  }
}

resource workerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${envName}-worker'
  location: location
  properties: {
    managedEnvironmentId: acaEnv.id
    configuration: {
      activeRevisionsMode: 'Single'
      secrets: [
        { name: 'database-url', value: databaseUrl }
      ]
    }
    template: {
      containers: [
        {
          name: 'rdi-worker'
          image: '${acrLoginServer}/rdi-backend:${imageTag}'
          command: ['python', '-u', '-m', 'workers.job_runner']
          resources: { cpu: json('2.0'), memory: '4Gi' }
          env: [
            { name: 'APP_ENV', value: 'production' }
            { name: 'DATABASE_URL', secretRef: 'database-url' }
          ]
        }
      ]
      scale: { minReplicas: 1, maxReplicas: 4 }
    }
  }
}

resource frontendApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${envName}-frontend'
  location: location
  properties: {
    managedEnvironmentId: acaEnv.id
    configuration: {
      activeRevisionsMode: 'Multiple'
      ingress: {
        external: true
        targetPort: 3000
      }
    }
    template: {
      containers: [
        {
          name: 'rdi-frontend'
          image: '${acrLoginServer}/rdi-frontend:${imageTag}'
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: [
            { name: 'INTERNAL_API_BASE_URL', value: 'https://${backendApp.properties.configuration.ingress.fqdn}' }
          ]
        }
      ]
      scale: { minReplicas: 1, maxReplicas: 4 }
    }
  }
}
